// Standalone Verilator testbench for the G6.6b texture unit.
//
// Build/run with tests/tmu/run.sh.  The C++ fixed-point model below is the
// normative comparator: every active lane's RGBA F32 bits must match exactly.
// The float reference is only consulted for the <=1 LSB bilinear edge check
// (see tests/run_tex_sim.py for the ICD-side version).

#include "VTextureUnit.h"
#include "verilated.h"

#include "../../sw/vulkan/include/aurora/backend.hpp"
#include "../../sw/vulkan/src/backend/srgb_lut.h"
#include "../../sw/vulkan/src/backend/bc_decode.h"
#include "../../sw/vulkan/src/backend/astc_decode.h"
#include "../../tests/astc_test_blocks.h"
#include "../../tests/astc_random_blocks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <vector>
#include <string>
#include <vector>

static VTextureUnit *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

static constexpr uint32_t M32 = 0xffffffffu;

static uint32_t f2b(float f) {
  uint32_t v;
  std::memcpy(&v, &f, 4);
  return v;
}
// Exact UNORM/SNORM raw -> F32 bits reference matching RefBackend decode_f32
// (double division rounded to binary32; SNORM clamps -min to -1.0).
static uint32_t unorm_ref_bits(uint32_t raw, uint32_t bits) {
  const double maxv = static_cast<double>((1ull << bits) - 1ull);
  return f2b(static_cast<float>(static_cast<double>(raw) / maxv));
}
static uint32_t snorm_ref_bits(uint32_t raw, uint32_t bits) {
  const int64_t sign = int64_t{1} << (bits - 1);
  const int64_t maxv = sign - 1;
  int64_t s = static_cast<int64_t>(raw & ((1u << bits) - 1u));
  if (s & sign) s -= (int64_t{1} << bits);
  double v = static_cast<double>(s) / static_cast<double>(maxv);
  if (v < -1.0) v = -1.0;
  return f2b(static_cast<float>(v));
}

// Exact packed unsigned-float reference matching format_info.cpp helpers.
static uint32_t ufloat11_ref_bits(uint32_t v) {
  const uint32_t exp = (v >> 6) & 0x1fu;
  const uint32_t mant = v & 0x3fu;
  if (exp == 0)
    return f2b(static_cast<float>(mant) / 64.0f * std::ldexp(1.0f, -14));
  if (exp == 31) return mant == 0 ? 0x7f800000u : 0x7fc00000u;
  return f2b((1.0f + static_cast<float>(mant) / 64.0f) *
             std::ldexp(1.0f, static_cast<int>(exp) - 15));
}
static uint32_t ufloat10_ref_bits(uint32_t v) {
  const uint32_t exp = (v >> 5) & 0x1fu;
  const uint32_t mant = v & 0x1fu;
  if (exp == 0)
    return f2b(static_cast<float>(mant) / 32.0f * std::ldexp(1.0f, -14));
  if (exp == 31) return mant == 0 ? 0x7f800000u : 0x7fc00000u;
  return f2b((1.0f + static_cast<float>(mant) / 32.0f) *
             std::ldexp(1.0f, static_cast<int>(exp) - 15));
}
static uint32_t e5b9g9r9_ref_bits(uint32_t word, uint32_t shift) {
  const uint32_t exp = (word >> 27) & 0x1fu;
  const uint32_t mant = (word >> shift) & 0x1ffu;
  return f2b(static_cast<float>(mant) *
             std::ldexp(1.0f, -24 + static_cast<int>(exp)));
}
static void decode_b10g11r11_ref(uint32_t word, uint32_t out[4]) {
  out[0] = ufloat11_ref_bits(word & 0x7ffu);
  out[1] = ufloat11_ref_bits((word >> 11) & 0x7ffu);
  out[2] = ufloat10_ref_bits((word >> 22) & 0x3ffu);
  out[3] = f2b(1.0f);
}
static void decode_e5b9g9r9_ref(uint32_t word, uint32_t out[4]) {
  out[0] = e5b9g9r9_ref_bits(word, 0);
  out[1] = e5b9g9r9_ref_bits(word, 9);
  out[2] = e5b9g9r9_ref_bits(word, 18);
  out[3] = f2b(1.0f);
}

// ---------------------------------------------------------------- fixed model
// floor(clamp01(x) * 65536)
static uint32_t q16_clamped(float x) {
  if (std::isnan(x)) return 0;
  if (x <= 0.0f) return 0;
  if (x >= 1.0f) return 1u << 16;
  return static_cast<uint32_t>(std::floor(static_cast<double>(x) * 65536.0));
}
// floor(x * 65536) mod 65536
static uint32_t q16_frac(float x) {
  if (std::isnan(x) || std::isinf(x)) return 0;
  double f = static_cast<double>(x) - std::floor(static_cast<double>(x));
  return static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
}
static uint32_t clampIndex(int64_t i, uint32_t n) {
  if (i < 0) i = 0;
  if (static_cast<uint64_t>(i) >= n) i = static_cast<int64_t>(n) - 1;
  return static_cast<uint32_t>(i);
}
// Q16 MIRRORED_REPEAT: the fractional part, flipped for odd floor(x).
static uint32_t q16_mirror(float x) {
  if (std::isnan(x) || std::isinf(x)) return 0;
  const uint32_t frac = q16_frac(x);
  return (static_cast<int64_t>(std::floor(static_cast<double>(x))) & 1)
             ? 65536u - frac
             : frac;
}
static uint32_t coord_q16(float x, uint32_t mode) {
  if (mode == 1) return q16_frac(x);
  if (mode == 2) return q16_mirror(x);
  if (mode == 4) {
    // MIRROR_CLAMP_TO_EDGE: |x| mirror once, then clamp to [0,1].
    if (std::isnan(x)) return 0;
    return q16_clamped(std::fabs(x));
  }
  return q16_clamped(x);
}
static bool outside01(float x) {
  return std::isnan(x) || std::isinf(x) || x < 0.0f || x > 1.0f;
}

static uint8_t mem[1 << 20];

static uint32_t mem32(uint64_t a) {
  return static_cast<uint32_t>(mem[a]) |
         (static_cast<uint32_t>(mem[a + 1]) << 8) |
         (static_cast<uint32_t>(mem[a + 2]) << 16) |
         (static_cast<uint32_t>(mem[a + 3]) << 24);
}
static void put32(uint64_t a, uint32_t v) {
  for (int i = 0; i < 4; i++) mem[a + i] = (v >> (8 * i)) & 0xff;
}
static void put64(uint64_t a, uint64_t v) {
  for (int i = 0; i < 8; i++) mem[a + i] = (v >> (8 * i)) & 0xff;
}

struct Desc {
  uint64_t base = 0x1000;
  uint32_t width = 4, height = 4, pitch = 16;
  uint32_t filter = 0, wrapU = 0, wrapV = 0, format = 0;
  uint32_t mipCount = 0, mipStride = 0, flags = 0;
  uint32_t layerCount = 0;  // high 16 bits of the MIP_COUNT word
  // Packed VkImageView component swizzle word (ADDRESS_U bits 16..27).
  uint32_t swizzle = 0;
  // Low MIP_COUNT bit 15: mipStride carries the absolute per-layer stride
  // while the view's mip levels remain packed relative to its base mip.
  bool layerStrideMode = false;
};
static void writeDesc(uint64_t addr, const Desc &d) {
  put64(addr + 0x00, d.base);
  put32(addr + 0x08, d.width);
  put32(addr + 0x0c, d.height);
  put32(addr + 0x10, d.pitch);
  put32(addr + 0x14, d.filter);
  put32(addr + 0x18, d.wrapU | (d.swizzle << 16));
  put32(addr + 0x1c, d.wrapV);
  put32(addr + 0x20, d.format);
  put32(addr + 0x24,
        (d.mipCount & 0xffffu) | (d.layerStrideMode ? 0x8000u : 0u) |
            (d.layerCount << 16));
  put32(addr + 0x28, d.mipStride);
  put32(addr + 0x2c, d.flags);
}

// Mip level geometry, matching the RTL/emulator contract: level 0 uses the
// descriptor width/height/pitch; each next level halves the dimensions and is
// tightly packed.  A non-zero mipStride places level i at base + i*stride.
struct Level {
  uint64_t base = 0;
  uint32_t w = 1, h = 1, d = 1, pitch = 4, rows = 1;
  uint64_t slice = 4;
};
static bool is_volume(const Desc &d) { return (d.flags & (1u << 28)) != 0; }
// FLAGS bits 31:29 = 110 on a volume descriptor encodes W
// MIRROR_CLAMP_TO_EDGE; bit 31 is otherwise the ASTC HDR-profile selector.
static bool volume_w_mirror_clamp(const Desc &d) {
  return is_volume(d) && ((d.flags >> 31) & 1u) != 0 &&
         (((d.flags >> 29) & 3u) == 2u);
}
static uint32_t wrap_w(const Desc &d) {
  if (!is_volume(d)) return 0u;
  return volume_w_mirror_clamp(d) ? 4u : ((d.flags >> 29) & 3u);
}
static bool cube_non_seamless(const Desc &d) {
  return (d.flags & (1u << 27)) != 0 && !is_volume(d) &&
         ((d.flags >> 29) & 1u) != 0;
}
static bool is_bc(uint32_t fmt) { return fmt >= 4 && fmt <= 11; }
static bool is_astc_ldr(uint32_t fmt) { return fmt >= 16 && fmt <= 59; }
static bool is_astc_f16(uint32_t fmt) { return fmt >= 64 && fmt <= 77; }
static bool is_astc(uint32_t fmt) { return is_astc_ldr(fmt) || is_astc_f16(fmt); }
static bool is_comp(uint32_t fmt) { return is_bc(fmt) || is_astc(fmt); }
static uint32_t hdr_f16_format(uint32_t std_fmt) {
  return 64u + (std_fmt - 16u) / 2u;
}
static bool is_depth(uint32_t fmt) { return fmt >= 12 && fmt <= 15; }
static bool is_input_ds(uint32_t fmt) { return fmt >= 120 && fmt <= 127; }
// VK_EXT_4444_formats generic Vulkan-magic format encodings (large magic).
static constexpr uint32_t kMagicA4R4G4B4 = 0xbb9ffa20u;
static constexpr uint32_t kMagicA4B4G4R4 = 0xbb9ffa21u;
static bool is_4444_magic(uint32_t fmt) {
  return fmt == kMagicA4R4G4B4 || fmt == kMagicA4B4G4R4;
}
static uint32_t fmt_bpp(uint32_t fmt) {
  if (is_4444_magic(fmt)) return 2;
  if (fmt == 123) return 1;
  if (fmt == 120) return 2;
  if (fmt == 126 || fmt == 127) return 8;
  return fmt == 12 ? 1 : (fmt == 13 || fmt == 14) ? 2 : 4;
}
static uint32_t aniso_n(const Desc &d) { return 1u << ((d.flags >> 4) & 3u); }
static bool compare_enabled(const Desc &d) {
  return is_depth(d.format) && ((d.flags >> 6) & 1u) != 0;
}
static uint32_t compare_op(const Desc &d) { return (d.flags >> 16) & 7u; }
static uint32_t block_bytes(uint32_t fmt) {
  if (is_astc(fmt)) return 16;
  return (fmt == 6 || fmt == 7 || fmt == 8 || fmt == 9 || fmt == 11) ? 16 : 8;
}
static void block_dims(uint32_t fmt, uint32_t *bw, uint32_t *bh) {
  if (is_astc(fmt)) aurora::tex::astc_block_dims(fmt, bw, bh);
  else { *bw = 4; *bh = 4; }
}
static uint64_t layerStrideOf(const Desc &d) {
  const uint32_t mips = d.mipCount <= 1 ? 1 : d.mipCount;
  if (d.layerStrideMode) return d.mipStride;
  if (d.mipStride) return static_cast<uint64_t>(d.mipStride) * mips;
  const bool comp = is_comp(d.format);
  uint32_t bw = 4, bh = 4;
  block_dims(d.format, &bw, &bh);
  uint64_t total = 0;
  for (uint32_t j = 0; j < mips; j++) {
    const uint32_t w = std::max(1u, d.width >> j);
    const uint32_t h = std::max(1u, d.height >> j);
    const uint32_t dd = is_volume(d) ? std::max(1u, d.layerCount >> j) : 1u;
    const uint32_t p = j == 0 ? d.pitch
                              : (comp ? ((w + bw - 1) / bw) * block_bytes(d.format)
                                      : w * fmt_bpp(d.format));
    const uint32_t rows = comp ? (h + bh - 1) / bh : h;
    total += static_cast<uint64_t>(p) * rows * dd;
  }
  return total;
}
static Level levelOf(const Desc &d, uint32_t i, uint32_t layer = 0) {
  Level l;
  l.w = std::max(1u, d.width >> i);
  l.h = std::max(1u, d.height >> i);
  l.d = is_volume(d) ? std::max(1u, d.layerCount >> i) : 1u;
  const bool comp = is_comp(d.format);
  uint32_t bw = 4, bh = 4;
  block_dims(d.format, &bw, &bh);
  if (i == 0) {
    l.pitch = d.pitch;
  } else {
    l.pitch = comp ? ((l.w + bw - 1) / bw) * block_bytes(d.format)
                   : l.w * fmt_bpp(d.format);
  }
  l.rows = comp ? (l.h + bh - 1) / bh : l.h;
  l.slice = static_cast<uint64_t>(l.pitch) * l.rows;
  uint64_t off = 0;
  if (d.mipStride && !d.layerStrideMode) {
    off = static_cast<uint64_t>(i) * d.mipStride;
  } else {
    for (uint32_t j = 0; j < i; j++) {
      const uint32_t w = std::max(1u, d.width >> j);
      const uint32_t h = std::max(1u, d.height >> j);
      const uint32_t dd = is_volume(d) ? std::max(1u, d.layerCount >> j) : 1u;
      const uint32_t p = j == 0 ? d.pitch
                                : (comp ? ((w + bw - 1) / bw) * block_bytes(d.format)
                                        : w * fmt_bpp(d.format));
      const uint32_t rows = comp ? (h + bh - 1) / bh : h;
      off += static_cast<uint64_t>(p) * rows * dd;
    }
  }
  l.base = d.base + static_cast<uint64_t>(layer) * layerStrideOf(d) + off;
  return l;
}
static void putTexel(uint64_t base, uint32_t pitch, uint32_t x, uint32_t y,
                     uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  uint64_t p = base + static_cast<uint64_t>(y) * pitch + 4ull * x;
  mem[p] = r; mem[p + 1] = g; mem[p + 2] = b; mem[p + 3] = a;
}
static void putBlock(uint64_t base, uint32_t pitch, uint32_t bx, uint32_t by,
                     uint32_t blockBytes, const uint8_t *data) {
  uint64_t p = base + static_cast<uint64_t>(by) * pitch + bx * blockBytes;
  for (uint32_t i = 0; i < blockBytes; i++) mem[p + i] = data[i];
}
// One 8-byte BC1 colour block: two RGB565 endpoints + 32 two-bit indices.
static void makeBc1Block(uint16_t c0, uint16_t c1, uint32_t indices,
                         uint8_t out[8]) {
  out[0] = c0 & 0xff; out[1] = c0 >> 8;
  out[2] = c1 & 0xff; out[3] = c1 >> 8;
  for (int i = 0; i < 4; i++) out[4 + i] = (indices >> (8 * i)) & 0xff;
}
static std::array<uint8_t, 4> getTexel(uint64_t base, uint32_t pitch,
                                       uint32_t x, uint32_t y) {
  uint64_t p = base + static_cast<uint64_t>(y) * pitch + 4ull * x;
  return {mem[p], mem[p + 1], mem[p + 2], mem[p + 3]};
}

// Exact fixed-point sample for one lane.  op: 0 TEX, 1 TXL, 3 TLD.
// Returns RGBA bits: F32 for colour/sRGB/depth-compare formats, raw integer
// for RGBA8 UINT/SINT.  BC formats decode to RGBA8 before filtering.
static bool is_nan32(uint32_t x) {
  return (x & 0x7f800000u) == 0x7f800000u && (x & 0x007fffffu) != 0;
}
static bool cmp_int(uint32_t op, uint64_t a, uint64_t b) {
  switch (op) {
    case 1: return a < b;
    case 2: return a == b;
    case 3: return a <= b;
    case 4: return a > b;
    case 5: return a != b;
    case 6: return a >= b;
    case 7: return true;
    default: return false;
  }
}
static bool cmp_float(uint32_t op, uint32_t a, uint32_t b) {
  const bool an = is_nan32(a), bn = is_nan32(b);
  const bool az = (a & 0x7fffffffu) == 0, bz = (b & 0x7fffffffu) == 0;
  const bool eq = (a == b) || (az && bz);
  const bool sa = (a >> 31) != 0, sb = (b >> 31) != 0;
  const bool lt = (sa != sb) ? (sa && !(az && bz))
                             : (sa ? (a & 0x7fffffffu) > (b & 0x7fffffffu)
                                   : (a & 0x7fffffffu) < (b & 0x7fffffffu));
  const bool ordered = !an && !bn;
  switch (op) {
    case 1: return ordered && lt;
    case 2: return ordered && eq;
    case 3: return ordered && (lt || eq);
    case 4: return ordered && !lt && !eq;
    case 5: return !ordered || !eq;
    case 6: return ordered && !lt;
    case 7: return true;
    default: return false;
  }
}
static uint32_t ref_unorm(uint32_t refBits, uint32_t maxv) {
  float f;
  std::memcpy(&f, &refBits, 4);
  const uint64_t q = q16_clamped(f);
  return static_cast<uint32_t>((q * maxv + 32768) >> 16);
}
static uint32_t cmp_bit(const Desc &d, uint32_t raw, uint32_t refBits) {
  bool pass;
  if (d.format == 15) {
    pass = cmp_float(compare_op(d), refBits, raw);
  } else {
    const uint32_t maxv = d.format == 12 ? 255u : 65535u;
    pass = cmp_int(compare_op(d), ref_unorm(refBits, maxv), raw);
  }
  return pass ? 255u : 0u;
}

static bool layerFromBits(uint32_t bits, uint32_t count, uint32_t *out) {
  const uint32_t sign = bits >> 31;
  const uint32_t exp = (bits >> 23) & 0xffu;
  const uint32_t frac = bits & 0x7fffffu;
  if (exp == 0xffu || exp >= 134u) return false;
  const uint64_t mant = exp == 0 ? frac : (0x800000ull | frac);
  const uint32_t sh = exp == 0 ? 133u : (134u - exp);
  uint64_t absFloor = 0;
  bool discarded = false;
  if (sh >= 80u) {
    discarded = mant != 0;
  } else {
    absFloor = mant >> sh;
    discarded = (mant & ((1ull << sh) - 1ull)) != 0;
  }
  const int64_t q = sign
      ? -static_cast<int64_t>(absFloor + (discarded ? 1ull : 0ull))
      : static_cast<int64_t>(absFloor);
  const int64_t rounded = q + 32768;
  const int64_t l = rounded >= 0 ? (rounded >> 16)
                                 : -(((-rounded) + 65535) >> 16);
  if (l < 0 || l >= static_cast<int64_t>(count)) return false;
  *out = static_cast<uint32_t>(l);
  return true;
}
// G6.6k exact cube direction contract (shared with backend.hpp/emu/RTL).
static uint32_t dirMagnitude(uint32_t bits) {
  const uint32_t exp = (bits >> 23) & 0xffu;
  const uint32_t frac = bits & 0x7fffffu;
  if (exp == 0xffu) return frac == 0 ? 0x400000u : 0u;
  const uint64_t mant = exp == 0 ? frac : (0x800000ull | frac);
  const int shift = exp == 0 ? -133 : static_cast<int>(exp) - 134;
  if (shift >= 0) {
    if (shift > 22) return 0x400000u;
    const uint64_t val = mant << shift;
    return val > 0x400000ull ? 0x400000u : static_cast<uint32_t>(val);
  }
  uint32_t rs = static_cast<uint32_t>(-shift);
  if (rs > 63u) rs = 63u;
  const uint64_t val = mant >> rs;
  return val > 0x400000ull ? 0x400000u : static_cast<uint32_t>(val);
}
static bool cubeMap(uint32_t xb, uint32_t yb, uint32_t zb,
                    uint32_t *face, uint32_t *sq, uint32_t *tq) {
  const uint32_t mx = dirMagnitude(xb), my = dirMagnitude(yb),
                 mz = dirMagnitude(zb);
  if ((mx | my | mz) == 0) return false;
  const bool nx = (xb >> 31) != 0, ny = (yb >> 31) != 0,
             nz = (zb >> 31) != 0;
  const bool majorX = mx >= my && mx >= mz;
  const bool majorY = !majorX && my >= mz;
  uint32_t ma = 0, scMag = 0, tcMag = 0;
  bool scNeg = false, tcNeg = false;
  if (majorX) {
    ma = mx;
    *face = nx ? 1u : 0u;
    scMag = mz;
    scNeg = nz != !nx;
    tcMag = my;
    tcNeg = !ny;
  } else if (majorY) {
    ma = my;
    *face = ny ? 3u : 2u;
    scMag = mx;
    scNeg = nx;
    tcMag = mz;
    tcNeg = nz != ny;
  } else {
    ma = mz;
    *face = nz ? 5u : 4u;
    scMag = mx;
    scNeg = nx != nz;
    tcMag = my;
    tcNeg = !ny;
  }
  auto axisQ = [&](uint32_t mag, bool neg) -> uint32_t {
    const int64_t sc = neg ? -static_cast<int64_t>(mag)
                           : static_cast<int64_t>(mag);
    const uint64_t num =
        static_cast<uint64_t>(static_cast<int64_t>(ma) + sc) << 15;
    return static_cast<uint32_t>(num / ma);
  };
  *sq = axisQ(scMag, scNeg);
  *tq = axisQ(tcMag, tcNeg);
  return true;
}
// G6.6n exact seamless cube tap mapping (shared with backend.hpp/emu/RTL).
struct CubeTap { uint32_t face, x, y; };
static CubeTap cubeFaceTap(uint32_t face, int64_t x, int64_t y,
                           uint32_t size, uint32_t wrapU, uint32_t wrapV,
                           bool *border) {
  auto idx = [size](int64_t v, uint32_t mode) -> uint32_t {
    if (mode == 1) {
      v %= static_cast<int64_t>(size);
      if (v < 0) v += static_cast<int64_t>(size);
      return static_cast<uint32_t>(v);
    }
    if (v < 0) v = 0;
    if (static_cast<uint64_t>(v) >= size) v = static_cast<int64_t>(size) - 1;
    return static_cast<uint32_t>(v);
  };
  const bool outU = x < 0 || static_cast<uint64_t>(x) >= size;
  const bool outV = y < 0 || static_cast<uint64_t>(y) >= size;
  if (border)
    *border = (wrapU == 3 && outU) || (wrapV == 3 && outV);
  return {face, idx(x, wrapU), idx(y, wrapV)};
}
static CubeTap cubeSeamlessTap(uint32_t face, int64_t x, int64_t y,
                               uint32_t size) {
  const int64_t n = size, m = n - 1;
  uint32_t f = face;
  int64_t cx = x, cy = y;
  for (int iter = 0; iter < 6; iter++) {
    if (cx >= 0 && cx < n && cy >= 0 && cy < n) break;
    uint32_t nf = f;
    int64_t nx = cx, ny = cy;
    const int side = (cx < 0) ? 0 : (cx >= n) ? 1 : (cy < 0) ? 2 : 3;
    if (f == 0) {
      if (side == 0) { nf = 4; nx = m; ny = cy; }
      else if (side == 1) { nf = 5; nx = 0; ny = cy; }
      else if (side == 2) { nf = 2; nx = m; ny = m - cx; }
      else { nf = 3; nx = m; ny = cx; }
    } else if (f == 1) {
      if (side == 0) { nf = 5; nx = m; ny = cy; }
      else if (side == 1) { nf = 4; nx = 0; ny = cy; }
      else if (side == 2) { nf = 2; nx = 0; ny = cx; }
      else { nf = 3; nx = 0; ny = m - cx; }
    } else if (f == 2) {
      if (side == 0) { nf = 1; nx = cy; ny = 0; }
      else if (side == 1) { nf = 0; nx = m - cy; ny = 0; }
      else if (side == 2) { nf = 5; nx = m - cx; ny = 0; }
      else { nf = 4; nx = cx; ny = 0; }
    } else if (f == 3) {
      if (side == 0) { nf = 1; nx = m - cy; ny = m; }
      else if (side == 1) { nf = 0; nx = cy; ny = m; }
      else if (side == 2) { nf = 4; nx = cx; ny = m; }
      else { nf = 5; nx = m - cx; ny = m; }
    } else if (f == 4) {
      if (side == 0) { nf = 1; nx = m; ny = cy; }
      else if (side == 1) { nf = 0; nx = 0; ny = cy; }
      else if (side == 2) { nf = 2; nx = cx; ny = m; }
      else { nf = 3; nx = cx; ny = 0; }
    } else {
      if (side == 0) { nf = 0; nx = m; ny = cy; }
      else if (side == 1) { nf = 1; nx = 0; ny = cy; }
      else if (side == 2) { nf = 2; nx = m - cx; ny = 0; }
      else { nf = 3; nx = m - cx; ny = m; }
    }
    f = nf; cx = nx; cy = ny;
  }
  return {f, static_cast<uint32_t>(cx), static_cast<uint32_t>(cy)};
}
static std::array<uint32_t, 4> modelSample(const Desc &d, int op, bool bilinear,
                                           uint32_t uBits, uint32_t vBits,
                                           uint32_t lodBits = 0,
                                           uint32_t refBits = 0,
                                           uint32_t dxuBits = 0,
                                           uint32_t dxvBits = 0,
                                           uint32_t dyuBits = 0,
                                           uint32_t dyvBits = 0,
                                           uint32_t layerBits = 0,
                                           uint32_t zBits = 0,
                                           uint32_t dxwBits = 0,
                                           uint32_t dywBits = 0,
                                           uint32_t tldLodBits = 0) {
  const uint32_t mips = d.mipCount <= 1 ? 1 : d.mipCount;
  (void)bilinear;
  // Filter word: legacy 0/1 shares min/mag; split bit 8 + bits 0/1 select
  // independent linear min/mag filters.  Fractional [minLod,maxLod] live in
  // bits 16..23 and 24..31.
  const bool min_linear = (d.filter & 1u) != 0;
  const bool mag_linear = (d.filter & 0x100u) != 0
                              ? ((d.filter & 2u) != 0)
                              : min_linear;
  bool lane_linear = min_linear;
  const uint32_t min_lod_q8 =
      (((d.flags >> 19) & 0xfu) << 8) | ((d.filter >> 16) & 0xffu);
  const uint32_t max_lod_q8 =
      (((d.flags >> 23) & 0xfu) << 8) | ((d.filter >> 24) & 0xffu);
  const bool bc = is_bc(d.format);
  const bool astc_ldr = is_astc_ldr(d.format);
  const bool hdr_f16 = is_astc_f16(d.format);
  const bool astc = astc_ldr || hdr_f16;
  const bool comp = bc || astc;
  const bool integer_fmt = d.format == 2 || d.format == 3;
  const bool depth = is_depth(d.format);
  const bool cmp = compare_enabled(d);
  const uint32_t bpp = fmt_bpp(d.format);
  const bool hdr_profile =
      (d.flags & (1u << 31)) != 0 && !volume_w_mirror_clamp(d);
  const bool srgb = d.format == 1 || d.format == 5 || d.format == 7 ||
                    d.format == 9 ||
                    (astc_ldr && (d.format & 1u) != 0 && !hdr_profile) ||
                    (d.flags & 1u) != 0;
  const uint32_t bb = comp ? block_bytes(d.format) : 0;
  uint32_t bw = 4, bh = 4;
  block_dims(d.format, &bw, &bh);
  auto encode = [&](uint8_t c) -> uint32_t {
    if (cmp) return f2b(c / 255.0f);
    if (integer_fmt) {
      if (d.format == 3)
        return static_cast<uint32_t>(static_cast<int32_t>(
            static_cast<int8_t>(c)));
      return c;
    }
    if (srgb) return aurora::tex::kSrgb8ToLinearBits[c];
    return f2b(c / 255.0f);
  };
  const bool cube = (d.flags & (1u << 27)) != 0;
  const bool cubeNS = cube_non_seamless(d);
  const bool volume = is_volume(d);
  const uint32_t ww = wrap_w(d);
  const uint32_t volDepth = volume ? d.layerCount : 1u;
  uint32_t layer = 0;
  uint32_t cubeQu = 0, cubeQv = 0, cubeFaceMapped = 0;
  const bool cubeFetch =
      cube && op == 3 && static_cast<int32_t>(lodBits) == 4;
  if (cube) {
    if (!cubeFetch) {
      uint32_t face = 0, sq = 0, tq = 0;
      if (!cubeMap(uBits, vBits, zBits, &face, &sq, &tq))
        return {0, 0, 0, 0};
      cubeFaceMapped = face;
      cubeQu = sq;
      cubeQv = tq;
      if ((d.flags & 0x80u) != 0) {
        if (op == 3) {
          // Cube TLD gather carries a signed integer cube index in ra+7.
          const int32_t idx = static_cast<int32_t>(layerBits);
          if (idx < 0 || idx >= static_cast<int32_t>(d.layerCount / 6u))
            return {0, 0, 0, 0};
          layer = face + static_cast<uint32_t>(idx) * 6u;
        } else {
          uint32_t idx = 0;
          if (!layerFromBits(layerBits, d.layerCount / 6u, &idx)) idx = 0;
          layer = face + idx * 6u;
        }
      } else {
        layer = face;
      }
    }
  } else if ((d.flags & 0x80u) != 0) {
    if (op == 3) {
      layer = static_cast<uint32_t>(static_cast<int32_t>(layerBits));
    } else if (!layerFromBits(layerBits, d.layerCount, &layer)) {
      layer = 0;
    }
  }
  auto fetch = [&](uint32_t mip, uint32_t x, uint32_t y, uint32_t lyr,
                   uint32_t z = 0) {
    Level l = levelOf(d, mip, lyr);
    const uint64_t zoff =
        volume ? static_cast<uint64_t>(z) * l.slice : 0;
    if (comp) {
      uint64_t p = l.base + zoff +
                   static_cast<uint64_t>(y / bh) * l.pitch +
                   static_cast<uint64_t>(x / bw) * bb;
      uint8_t block[16] = {0};
      for (uint32_t i = 0; i < bb; i++) block[i] = mem[p + i];
      aurora::tex::Rgba8 c{};
      if (astc_ldr) {
        if (!aurora::tex::decode_astc(d.format, block, x % bw, y % bh, &c,
                                      hdr_profile, volume)) {
          std::fprintf(stderr, "FAIL model ASTC decode\n");
          failures++;
        }
      } else {
        c = aurora::tex::decode_bc(d.format, block, (y & 3) * 4 + (x & 3));
      }
      return std::array<uint8_t, 4>{c.r, c.g, c.b, c.a};
    }
    uint64_t p = l.base + zoff +
                 static_cast<uint64_t>(y) * l.pitch + bpp * x;
    if (is_4444_magic(d.format)) {
      const uint32_t h = mem[p] | (static_cast<uint32_t>(mem[p + 1]) << 8);
      auto exp = [](uint32_t n) -> uint8_t {
        return static_cast<uint8_t>((n & 0xfu) * 17u);
      };
      if (d.format == kMagicA4R4G4B4) {
        return std::array<uint8_t, 4>{
            exp((h >> 8) & 0xfu), exp((h >> 4) & 0xfu), exp(h & 0xfu),
            exp((h >> 12) & 0xfu)};
      }
      return std::array<uint8_t, 4>{
          exp(h & 0xfu), exp((h >> 4) & 0xfu), exp((h >> 8) & 0xfu),
          exp((h >> 12) & 0xfu)};
    }
    return std::array<uint8_t, 4>{mem[p], mem[p + 1], mem[p + 2], mem[p + 3]};
  };
  auto fetch_raw = [&](uint32_t mip, uint32_t x, uint32_t y,
                       uint32_t lyr, uint32_t z = 0) -> uint32_t {
    Level l = levelOf(d, mip, lyr);
    uint64_t p = l.base + (volume ? static_cast<uint64_t>(z) * l.slice : 0) +
                 static_cast<uint64_t>(y) * l.pitch + bpp * x;
    if (bpp == 1) return mem[p];
    if (bpp == 2) return mem[p] | (static_cast<uint32_t>(mem[p + 1]) << 8);
    return mem32(p);
  };
  auto fetch_f16 = [&](uint32_t x, uint32_t y, uint32_t mip = 0) {
    Level l = levelOf(d, mip, layer);
    const uint64_t p = l.base +
        static_cast<uint64_t>(y / bh) * l.pitch +
        static_cast<uint64_t>(x / bw) * 16u;
    uint8_t block[16] = {0};
    for (uint32_t i = 0; i < 16; ++i) block[i] = mem[p + i];
    aurora::tex::AstcF16 c{};
    if (!aurora::tex::decode_astc_hdr_f16(d.format, block, x % bw, y % bh,
                                          &c)) {
      std::fprintf(stderr, "FAIL model ASTC HDR RGBA16F decode\n");
      failures++;
    }
    return std::array<uint32_t, 4>{
        aurora::tex::astc_half_to_f32(c.r),
        aurora::tex::astc_half_to_f32(c.g),
        aurora::tex::astc_half_to_f32(c.b),
        aurora::tex::astc_half_to_f32(c.a)};
  };
  bool tldBorder = false;
  if (op == 3) {
    if (is_input_ds(d.format)) {
      const uint32_t x = static_cast<uint32_t>(static_cast<int32_t>(uBits));
      const uint32_t y = static_cast<uint32_t>(static_cast<int32_t>(vBits));
      if (x >= d.width || y >= d.height) return {0, 0, 0, 0};
      Level lv = levelOf(d, 0, 0);
      const uint64_t p = lv.base + static_cast<uint64_t>(y) * lv.pitch +
                         static_cast<uint64_t>(x) * bpp;
      if (d.format == 123) return {mem[p], 0, 0, 1};
      if (d.format == 125) return {mem[p + 3], 0, 0, 1};
      if (d.format == 127) return {mem[p + 4], 0, 0, 1};
      uint32_t r = 0;
      if (d.format == 120) {
        const uint32_t raw = mem[p] | (static_cast<uint32_t>(mem[p + 1]) << 8);
        r = f2b(raw / 65535.0f);
      } else if (d.format == 121 || d.format == 126) {
        r = mem32(p);
      } else {  // 122 X8_D24 depth / 124 D24S8 depth
        const uint32_t raw = mem32(p) & 0xffffffu;
        r = f2b(raw / 16777215.0f);
      }
      return {r, 0, 0, f2b(1.0f)};
    }
    const int32_t tldLodI = static_cast<int32_t>(tldLodBits);
    if (tldLodI < 0 || static_cast<uint32_t>(tldLodI) >= mips)
      return {0, 0, 0, 0};
    const uint32_t tldMip = static_cast<uint32_t>(tldLodI);
    if (hdr_f16) {
      if (tldMip != 0) return {0, 0, 0, 0};
      const uint32_t x = static_cast<uint32_t>(static_cast<int32_t>(uBits));
      const uint32_t y = static_cast<uint32_t>(static_cast<int32_t>(vBits));
      return fetch_f16(x, y, tldMip);
    }
    uint32_t z = 0;
    if (volume) {
      const Level lv = levelOf(d, tldMip, 0);
      if (static_cast<int32_t>(layerBits) < 0 ||
          static_cast<int32_t>(layerBits) >= static_cast<int32_t>(lv.d))
        return {0, 0, 0, 0};
      z = layerBits;
    }
    uint32_t x = 0, y = 0;
    if (cube) {
      const int32_t tap = static_cast<int32_t>(lodBits);
      if (tap == 4) {
        // Bounded cube/cube-array integer texel fetch: signed u/v in
        // ra+0/1, flattened face/layer selector in ra+6.
        const uint32_t cubeLw = std::max(1u, d.width >> tldMip);
        const uint32_t cubeLh = std::max(1u, d.height >> tldMip);
        const int32_t li = static_cast<int32_t>(zBits);
        const int32_t xi = static_cast<int32_t>(uBits);
        const int32_t yi = static_cast<int32_t>(vBits);
        if (li < 0 || li >= static_cast<int32_t>(d.layerCount))
          return {0, 0, 0, 0};
        if (xi < 0 || yi < 0 || xi >= static_cast<int32_t>(cubeLw) ||
            yi >= static_cast<int32_t>(cubeLh))
          return {0, 0, 0, 0};
        x = static_cast<uint32_t>(xi);
        y = static_cast<uint32_t>(yi);
        layer = static_cast<uint32_t>(li);
      } else {
        // Cube TLD gather tap: tap selector 0..3 in ra+2 (lodBits), signed
        // integer cube index in ra+7.  Face-local footprint origin from
        // Q16.16 S/T.
        if (tap < 0 || tap > 3) return {0, 0, 0, 0};
        auto floor_div = [](int64_t a, int64_t b) -> int64_t {
          int64_t q = a / b;
          const int64_t r = a % b;
          if (r != 0 && ((r < 0) != (b < 0))) --q;
          return q;
        };
        const uint32_t cubeLw = std::max(1u, d.width >> tldMip);
        const int64_t sx = static_cast<int64_t>(cubeQu) * cubeLw;
        const int64_t sy = static_cast<int64_t>(cubeQv) * cubeLw;
        const int64_t x0 = floor_div(sx - 32768, 65536);
        const int64_t y0 = floor_div(sy - 32768, 65536);
        const int32_t dxs[4] = {0, 1, 1, 0};
        const int32_t dys[4] = {1, 1, 0, 0};
        const uint32_t cubeBase =
            (d.flags & 0x80u) != 0
                ? static_cast<uint32_t>(static_cast<int32_t>(layerBits)) *
                      6u
                : 0u;
        const CubeTap ct =
            cubeNS ? cubeFaceTap(cubeFaceMapped, x0 + dxs[tap],
                                  y0 + dys[tap], cubeLw, d.wrapU, d.wrapV,
                                  &tldBorder)
                   : cubeSeamlessTap(cubeFaceMapped, x0 + dxs[tap],
                                     y0 + dys[tap], cubeLw);
        x = ct.x;
        y = ct.y;
        layer = cubeBase + ct.face;
      }
    } else {
      x = static_cast<uint32_t>(static_cast<int32_t>(uBits));
      y = static_cast<uint32_t>(static_cast<int32_t>(vBits));
    }
    if (cmp && d.format >= 12 && d.format <= 15) {
      // Bounded B1 raw-depth TLD: channel 0 is the unswizzled raw word
      // (R8/R16/D16 zero-extended, D32 F32 bits), zero G/B, alpha 1.0.
      uint32_t raw;
      if (tldBorder) {
        const bool white = ((d.flags >> 2) & 0x3u) == 2;
        raw = d.format == 15 ? (white ? f2b(1.0f) : 0u)
                             : (white ? (d.format == 12 ? 255u : 65535u)
                                      : 0u);
      } else {
        raw = fetch_raw(tldMip, x, y, layer, z);
      }
      return {raw, 0, 0, f2b(1.0f)};
    }
    if (tldBorder) {
      const uint32_t border = (d.flags >> 2) & 0x3u;
      if (integer_fmt) {
        if (border == 2) return {1, 1, 1, 1};
        return {0, 0, 0, border == 0 ? 0u : 1u};
      }
      const uint32_t one = f2b(1.0f), zero = f2b(0.0f);
      if (border == 2) return {one, one, one, one};
      return {zero, zero, zero, border == 0 ? zero : one};
    }
    auto c = fetch(tldMip, x, y, layer, z);
    return {encode(c[0]), encode(c[1]), encode(c[2]), encode(c[3])};
  }
  float u, v, w = 0.0f;
  std::memcpy(&u, &uBits, 4);
  std::memcpy(&v, &vBits, 4);
  if (volume) std::memcpy(&w, &layerBits, 4);
  if (hdr_f16 && !cube &&
      ((d.wrapU == 3 && outside01(u)) ||
       (d.wrapV == 3 && outside01(v)) ||
       (volume && ww == 3 && outside01(w)))) {
    if (cmp) {
      const uint32_t border = (d.flags >> 2) & 0x3;
      const uint32_t white = border == 2 ? 1u : 0u;
      uint32_t raw;
      if (d.format == 15) raw = white ? f2b(1.0f) : 0u;
      else raw = white ? (d.format == 12 ? 255u : 65535u) : 0u;
      const uint32_t b = cmp_bit(d, raw, refBits);
      const uint32_t e = f2b(static_cast<float>(b) / 255.0f);
      return {e, e, e, e};
    }
    const uint32_t border = (d.flags >> 2) & 0x3;
    if (integer_fmt) {
      if (border == 2) return {1, 1, 1, 1};
      return {0, 0, 0, border == 0 ? 0u : 1u};
    }
    const uint32_t one = f2b(1.0f), zero = f2b(0.0f);
    if (border == 2) return {one, one, one, one};
    return {zero, zero, zero, border == 0 ? zero : one};
  }
  auto coord_signed_q16 = [&](float x, uint32_t mode) -> int64_t {
    if (mode != 3) return static_cast<int64_t>(coord_q16(x, mode));
    if (std::isnan(x)) return 0;
    if (std::isinf(x)) x = x > 0.0f ? 3.0f : -2.0f;
    x = std::min(3.0f, std::max(-2.0f, x));
    return static_cast<int64_t>(
        std::floor(static_cast<double>(x) * 65536.0));
  };
  const int64_t qu = cube ? static_cast<int64_t>(cubeQu)
                          : coord_signed_q16(u, d.wrapU);
  const int64_t qv = cube ? static_cast<int64_t>(cubeQv)
                          : coord_signed_q16(v, d.wrapV);
  const int64_t qw = volume ? coord_signed_q16(w, ww) : 0;
  if (hdr_f16) {
    const uint32_t x = clampIndex(
        static_cast<int64_t>((static_cast<uint64_t>(qu) * d.width) >> 16),
        d.width);
    const uint32_t y = clampIndex(
        static_cast<int64_t>((static_cast<uint64_t>(qv) * d.height) >> 16),
        d.height);
    return fetch_f16(x, y);
  }

  // G6.6f derivative conversion shared with the RTL/emulator/RefBackend.
  auto deriv_mag = [](uint32_t bits) -> uint32_t {
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t frac = bits & 0x007fffffu;
    if (exp == 0xffu) return frac == 0 ? 0x400000u : 0u;
    uint64_t mant = exp == 0 ? frac : (frac | 0x00800000u);
    const int shift = exp == 0 ? -133 : static_cast<int>(exp) - 134;
    uint64_t val = shift >= 0 ? (mant << shift) : (mant >> -shift);
    return static_cast<uint32_t>(std::min<uint64_t>(val, 0x400000u));
  };
  auto scaled = [&](uint32_t bits, uint32_t dim) -> uint64_t {
    return std::min<uint64_t>(
        static_cast<uint64_t>(deriv_mag(bits)) * dim, 0xffffffffull);
  };
  // Bounded rotated elliptical anisotropy: TEX/TXL keep the descriptor
  // maximum along U; TEX.GRAD uses the derivative covariance eigenvector,
  // minor-axis LOD and squared-eigenvalue tap tiers capped by the maximum.
  const uint32_t an = aniso_n(d);
  uint32_t eff_taps = an;
  uint32_t uv_taps = an;
  uint32_t w_taps = 1;
  bool ellipse = false;
  int32_t ellipse_cos = 65536, ellipse_sin = 0;
  uint64_t aniso_rho = 0;
  float txlLodRaw = 0.0f;
  if (op == 1) {
    std::memcpy(&txlLodRaw, &lodBits, 4);
    if (!std::isfinite(txlLodRaw)) txlLodRaw = 0.0f;
  }
  bool magnify = true;
  if (op == 6 || op == 9) {
    const int32_t sa0 = aurora::abi::texture_scaled_deriv_signed(
        dxuBits, d.width);
    const int32_t sb0 = aurora::abi::texture_scaled_deriv_signed(
        dxvBits, d.height);
    const int32_t sc0 = aurora::abi::texture_scaled_deriv_signed(
        dyuBits, d.width);
    const int32_t sd0 = aurora::abi::texture_scaled_deriv_signed(
        dyvBits, d.height);
    auto abs32 = [](int32_t v) -> uint64_t {
      return v < 0 ? static_cast<uint64_t>(-static_cast<int64_t>(v))
                   : static_cast<uint64_t>(v);
    };
    uint64_t maxd = std::max(std::max(abs32(sa0), abs32(sb0)),
                             std::max(abs32(sc0), abs32(sd0)));
    if (volume) {
      const int32_t se0 = aurora::abi::texture_scaled_deriv_signed(
          dxwBits, d.layerCount);
      const int32_t sf0 = aurora::abi::texture_scaled_deriv_signed(
          dywBits, d.layerCount);
      maxd = std::max(maxd, std::max(abs32(se0), abs32(sf0)));
    }
    magnify = maxd <= 65536ull;
  } else if (op == 1) {
    magnify = txlLodRaw <= 0.0f;
  }
  if (op == 6 || op == 9) {
    const uint64_t da = scaled(dxuBits, d.width);
    const uint64_t db = scaled(dxvBits, d.height);
    const uint64_t dc = scaled(dyuBits, d.width);
    const uint64_t dd = scaled(dyvBits, d.height);
    if (an <= 1) {
      eff_taps = 1;
      uv_taps = 1;
      w_taps = 1;
      aniso_rho = std::max(std::max(da, db), std::max(dc, dd));
      if (volume) {
        const uint64_t de = scaled(dxwBits, d.layerCount);
        const uint64_t df = scaled(dywBits, d.layerCount);
        aniso_rho = std::max(aniso_rho, std::max(de, df));
      }
    } else {
      const int32_t sa = aurora::abi::texture_scaled_deriv_signed(
          dxuBits, d.width);
      const int32_t sb = aurora::abi::texture_scaled_deriv_signed(
          dxvBits, d.height);
      const int32_t sc = aurora::abi::texture_scaled_deriv_signed(
          dyuBits, d.width);
      const int32_t sd = aurora::abi::texture_scaled_deriv_signed(
          dyvBits, d.height);
      if (volume) {
        const int32_t se = aurora::abi::texture_scaled_deriv_signed(
            dxwBits, d.layerCount);
        const int32_t sf = aurora::abi::texture_scaled_deriv_signed(
            dywBits, d.layerCount);
        const auto vol = aurora::abi::texture_aniso_volume(
            sa, sb, sc, sd, se, sf, an,
            aurora::abi::texture_aniso_budget(min_linear ? 1u : 0u));
        eff_taps = vol.subsamples;
        uv_taps = vol.uv_taps;
        w_taps = vol.w_taps;
        ellipse = true;
        ellipse_cos = vol.cos_q16;
        ellipse_sin = vol.sin_q16;
        aniso_rho = vol.minor_len_q16;
      } else {
        const auto ep =
            aurora::abi::texture_aniso_ellipse(sa, sb, sc, sd, an);
        eff_taps = ep.taps;
        uv_taps = ep.taps;
        w_taps = 1;
        ellipse = true;
        ellipse_cos = ep.cos_q16;
        ellipse_sin = ep.sin_q16;
        aniso_rho = ep.minor_len_q16;
      }
    }
  } else if (volume && an > 1) {
    const auto vol = aurora::abi::texture_aniso_volume_fixed(
        an, aurora::abi::texture_aniso_budget(min_linear ? 1u : 0u));
    eff_taps = vol.subsamples;
    uv_taps = vol.uv_taps;
    w_taps = 1;
    ellipse = false;
  }
  if (magnify) {
    eff_taps = 1;
    uv_taps = 1;
    w_taps = 1;
    ellipse = false;
    ellipse_cos = 65536;
    ellipse_sin = 0;
  }
  lane_linear = magnify ? mag_linear : min_linear;
  auto wrap_idx = [&](int64_t i, uint32_t n, uint32_t mode) -> uint32_t {
    if (mode == 1) {
      i %= static_cast<int64_t>(n);
      if (i < 0) i += static_cast<int64_t>(n);
      return static_cast<uint32_t>(i);
    }
    return clampIndex(i, n);
  };
  auto border_tap8 = [&]() -> std::array<uint8_t, 4> {
    const uint32_t border = (d.flags >> 2) & 0x3u;
    if (cmp) {
      const bool white = border == 2;
      uint32_t raw;
      if (d.format == 15) raw = white ? f2b(1.0f) : 0u;
      else raw = white ? (d.format == 12 ? 255u : 65535u) : 0u;
      const uint32_t b = cmp_bit(d, raw, refBits);
      return {static_cast<uint8_t>(b), static_cast<uint8_t>(b),
              static_cast<uint8_t>(b), static_cast<uint8_t>(b)};
    }
    if (integer_fmt) {
      if (border == 2) return {1, 1, 1, 1};
      return {0, 0, 0, static_cast<uint8_t>(border == 0 ? 0 : 1)};
    }
    if (border == 2) return {255, 255, 255, 255};
    return {0, 0, 0, static_cast<uint8_t>(border == 0 ? 0 : 255)};
  };
  auto sampleMip = [&](uint32_t mip, int32_t du, int32_t dv,
                       int32_t dw) {
    Level l = levelOf(d, mip, layer);
    if (volume) {
      const int64_t sx = static_cast<int64_t>(qu) * l.w + du;
      const int64_t sy = static_cast<int64_t>(qv) * l.h + dv;
      const int64_t sz = static_cast<int64_t>(qw) * l.d + dw;
      auto tap_at_raw = [&](int64_t rx, int64_t ry, int64_t rz)
          -> std::array<uint8_t, 4> {
        if ((d.wrapU == 3 && (rx < 0 || rx >= l.w)) ||
            (d.wrapV == 3 && (ry < 0 || ry >= l.h)) ||
            (ww == 3 && (rz < 0 || rz >= l.d)))
          return border_tap8();
        const uint32_t x = wrap_idx(rx, l.w, d.wrapU);
        const uint32_t y = wrap_idx(ry, l.h, d.wrapV);
        const uint32_t z = wrap_idx(rz, l.d, ww);
        if (cmp) {
          const uint32_t b =
              cmp_bit(d, fetch_raw(mip, x, y, layer, z), refBits);
          return std::array<uint8_t, 4>{static_cast<uint8_t>(b),
                                        static_cast<uint8_t>(b),
                                        static_cast<uint8_t>(b), 255};
        }
        return fetch(mip, x, y, layer, z);
      };
      if (!lane_linear) {
        return tap_at_raw(sx >> 16, sy >> 16, sz >> 16);
      }
      const int64_t fxs = sx - 32768;
      const int64_t fys = sy - 32768;
      const int64_t fzs = sz - 32768;
      const int64_t x0 = fxs >> 16, y0 = fys >> 16, z0 = fzs >> 16;
      const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
      const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
      const uint32_t tz = static_cast<uint32_t>(fzs) & 0xffffu;
      const int64_t invx = 65536 - tx, invy = 65536 - ty;
      auto bilin = [&](int64_t zraw) {
        const auto c00 = tap_at_raw(x0, y0, zraw);
        const auto c10 = tap_at_raw(x0 + 1, y0, zraw);
        const auto c01 = tap_at_raw(x0, y0 + 1, zraw);
        const auto c11 = tap_at_raw(x0 + 1, y0 + 1, zraw);
        std::array<uint8_t, 4> o{};
        for (int c = 0; c < 4; c++) {
          int64_t h0 = static_cast<int64_t>(c00[c]) * invx +
                       static_cast<int64_t>(c10[c]) * tx;
          int64_t h1 = static_cast<int64_t>(c01[c]) * invx +
                       static_cast<int64_t>(c11[c]) * tx;
          uint64_t val = static_cast<uint64_t>(h0) * invy +
                         static_cast<uint64_t>(h1) * ty;
          o[c] = static_cast<uint8_t>((val + (1ull << 31)) >> 32);
        }
        return o;
      };
      const auto b0 = bilin(z0), b1 = bilin(z0 + 1);
      std::array<uint8_t, 4> out{};
      for (int c = 0; c < 4; c++)
        out[c] = static_cast<uint8_t>(
            (b0[c] * (65536 - tz) + b1[c] * tz + 32768) >> 16);
      return out;
    }
    const int64_t sx = static_cast<int64_t>(qu) * l.w + du;
    const int64_t sy = static_cast<int64_t>(qv) * l.h + dv;
    const uint32_t cubeFace = cube ? (layer % 6u) : 0u;
    const uint32_t cubeBase = layer - cubeFace;
    auto tapAddr = [&](int64_t tx, int64_t ty, uint32_t *ox, uint32_t *oy,
                       uint32_t *ol) {
      if (cube && !cubeNS) {
        CubeTap ct = cubeSeamlessTap(cubeFace, tx, ty, l.w);
        *ox = ct.x; *oy = ct.y; *ol = cubeBase + ct.face;
      } else {
        *ox = wrap_idx(tx, l.w, d.wrapU);
        *oy = wrap_idx(ty, l.h, d.wrapV);
        *ol = layer;
      }
    };
    auto tap2d = [&](int64_t xi, int64_t yi) -> std::array<uint8_t, 4> {
      if ((!cube || cubeNS) &&
          ((d.wrapU == 3 && (xi < 0 || xi >= l.w)) ||
           (d.wrapV == 3 && (yi < 0 || yi >= l.h))))
        return border_tap8();
      uint32_t mx = 0, my = 0, tl = layer;
      tapAddr(xi, yi, &mx, &my, &tl);
      if (cmp) {
        const uint32_t b = cmp_bit(d, fetch_raw(mip, mx, my, tl), refBits);
        return std::array<uint8_t, 4>{static_cast<uint8_t>(b),
                                      static_cast<uint8_t>(b),
                                      static_cast<uint8_t>(b), 255};
      }
      return fetch(mip, mx, my, tl);
    };
    if (!lane_linear) {
      if (!cube || cubeNS) return tap2d(sx >> 16, sy >> 16);
      uint32_t x = 0, y = 0, tl = layer;
      if (du != 0 || dv != 0) {
        tapAddr(sx >> 16, sy >> 16, &x, &y, &tl);
      } else {
        x = clampIndex(sx >> 16, l.w);
        y = clampIndex(sy >> 16, l.h);
      }
      if (cmp) {
        const uint32_t b = cmp_bit(d, fetch_raw(mip, x, y, tl), refBits);
        return std::array<uint8_t, 4>{static_cast<uint8_t>(b),
                                      static_cast<uint8_t>(b),
                                      static_cast<uint8_t>(b), 255};
      }
      return fetch(mip, x, y, tl);
    }
    const int64_t fxs = sx - 32768;
    const int64_t fys = sy - 32768;
    int64_t x0 = fxs >> 16;  // arithmetic floor
    int64_t y0 = fys >> 16;
    uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
    uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
    const auto c00 = tap2d(x0, y0);
    const auto c10 = tap2d(x0 + 1, y0);
    const auto c01 = tap2d(x0, y0 + 1);
    const auto c11 = tap2d(x0 + 1, y0 + 1);
    std::array<uint8_t, 4> out{};
    const int64_t invx = 65536 - tx, invy = 65536 - ty;
    for (int c = 0; c < 4; c++) {
      int64_t h0 = static_cast<int64_t>(c00[c]) * invx +
                   static_cast<int64_t>(c10[c]) * tx;
      int64_t h1 = static_cast<int64_t>(c01[c]) * invx +
                   static_cast<int64_t>(c11[c]) * tx;
      uint64_t val = static_cast<uint64_t>(h0) * invy +
                     static_cast<uint64_t>(h1) * ty;
      out[c] = static_cast<uint8_t>((val + (1ull << 31)) >> 32);
    }
    return out;
  };
  auto anisoMip = [&](uint32_t mip) {
    std::array<uint8_t, 4> out{};
    uint32_t sum[4] = {0, 0, 0, 0};
    for (uint32_t sw = 0; sw < w_taps; sw++) {
      const int32_t dw =
          w_taps > 1
              ? aurora::abi::texture_aniso_ellipse_offset(w_taps, sw)
              : 0;
      for (uint32_t s = 0; s < uv_taps; s++) {
        int32_t du = 0, dv = 0;
        if (ellipse) {
          const int32_t off =
              aurora::abi::texture_aniso_ellipse_offset(uv_taps, s);
          aurora::abi::texture_aniso_rotate(ellipse_cos, ellipse_sin, off,
                                            &du, &dv);
        } else {
          du = aurora::abi::texture_aniso_fixed_offset(uv_taps, s);
        }
        auto c = sampleMip(mip, du, dv, dw);
        for (int ch = 0; ch < 4; ch++) sum[ch] += c[ch];
      }
    }
    const uint32_t subsamples = uv_taps * w_taps;
    for (int ch = 0; ch < 4; ch++)
      out[ch] = static_cast<uint8_t>(
          (sum[ch] + subsamples / 2) / subsamples);
    return out;
  };

  float lodf = txlLodRaw;
  lodf = std::min(std::max(lodf, 0.0f), 32.0f);
  const int32_t biasQ = static_cast<int8_t>((d.flags >> 8) & 0xff) * 4096;
  int64_t lq;
  if (op == 6 || op == 9) {
    lq = aurora::abi::texture_lod_from_rho_q16(aniso_rho) + biasQ;
  } else {
    lq = static_cast<int64_t>(std::floor(static_cast<double>(lodf) *
                                         65536.0)) + biasQ;
  }
  const int64_t max_lq16 = static_cast<int64_t>(mips - 1) << 16;
  const int64_t lo =
      std::min(static_cast<int64_t>(min_lod_q8) << 8, max_lq16);
  const int64_t hi =
      std::min(static_cast<int64_t>(max_lod_q8) << 8, max_lq16);
  lq = std::min(std::max(lq, std::min(lo, hi)), hi);
  const bool tri = (d.flags & 2u) && op != 3 && mips > 1;
  std::array<uint8_t, 4> c{};
  if (tri) {
    const uint32_t a = static_cast<uint32_t>(lq >> 16);
    uint32_t w = static_cast<uint32_t>(lq & 0xffff);
    const uint32_t b = std::min(a + 1, mips - 1);
    if (a == b) w = 0;
    auto ca = anisoMip(a), cb = anisoMip(b);
    for (int ch = 0; ch < 4; ch++)
      c[ch] = static_cast<uint8_t>((ca[ch] * (65536 - w) + cb[ch] * w +
                                    32768) >> 16);
  } else {
    const uint32_t mip = std::min<uint32_t>(
        static_cast<uint32_t>((lq + 0x8000) >> 16), mips - 1);
    c = anisoMip(mip);
  }
  (void)depth;
  std::array<uint32_t, 4> res;
  if (cmp) {
    const uint32_t e = encode(c[0]);
    res = {e, e, e, e};
  } else {
    res = {encode(c[0]), encode(c[1]), encode(c[2]), encode(c[3])};
  }
  if (d.swizzle != 0) {
    const bool raw_int = integer_fmt && !cmp;
    const std::array<uint32_t, 4> src = res;
    for (int ch = 0; ch < 4; ch++) {
      const uint32_t code = (d.swizzle >> (3 * ch)) & 7u;
      if (code == 1) res[ch] = 0;
      else if (code == 2) res[ch] = raw_int ? 1u : f2b(1.0f);
      else if (code >= 3 && code <= 6) res[ch] = src[code - 3];
    }
  }
  return res;
}

// ------------------------------------------------------------- memory pipeline
struct Pending {
  uint64_t line;
  uint64_t readyCycle;
};
static std::deque<Pending> pending;
static bool respValid = false;
static uint64_t respLine = 0;
static uint64_t memReqs = 0;

static void fillLine(uint64_t line, uint32_t *words) {
  for (int i = 0; i < 16; i++) words[i] = mem32((line & ~63ull) + 4 * i);
}
static void memInputs() {
  dut->io_mem_resp_valid = respValid;
  for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = 0;
  if (respValid) {
    uint32_t w[16];
    fillLine(respLine, w);
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = w[i];
  }
}
static void memAfterEdge(bool reqFire, uint64_t reqAddr, bool respFire) {
  if (reqFire) {
    pending.push_back({reqAddr, cycles + 3});
    memReqs++;
  }
  if (respFire) respValid = false;
  if (!respValid && !pending.empty() && pending.front().readyCycle <= cycles) {
    respLine = pending.front().line;
    pending.pop_front();
    respValid = true;
  }
}

// ------------------------------------------------------------------ TMU driver
static uint32_t *uregs[32];
static uint32_t *vregs[32];
static uint32_t *lregs[32];
static uint32_t *dregs[32];
static uint32_t *drcregs[32];
static uint32_t *gxuregs[32];
static uint32_t *gxvregs[32];
static uint32_t *gyuregs[32];
static uint32_t *gyvregs[32];
static uint32_t *dxwregs[32];
static uint32_t *dywregs[32];
static uint32_t *rregs[32];
static uint32_t *gregs[32];
static uint32_t *bregs[32];
static uint32_t *aregs[32];
static uint32_t *layregs[32];
static uint32_t *zregs[32];
static uint32_t *breqs[32];

#define PTRS(name, field)                                                   \
  do {                                                                      \
    name[0] = &dut->io_##field##_0;  name[1] = &dut->io_##field##_1;        \
    name[2] = &dut->io_##field##_2;  name[3] = &dut->io_##field##_3;        \
    name[4] = &dut->io_##field##_4;  name[5] = &dut->io_##field##_5;        \
    name[6] = &dut->io_##field##_6;  name[7] = &dut->io_##field##_7;        \
    name[8] = &dut->io_##field##_8;  name[9] = &dut->io_##field##_9;        \
    name[10] = &dut->io_##field##_10; name[11] = &dut->io_##field##_11;     \
    name[12] = &dut->io_##field##_12; name[13] = &dut->io_##field##_13;     \
    name[14] = &dut->io_##field##_14; name[15] = &dut->io_##field##_15;     \
    name[16] = &dut->io_##field##_16; name[17] = &dut->io_##field##_17;     \
    name[18] = &dut->io_##field##_18; name[19] = &dut->io_##field##_19;     \
    name[20] = &dut->io_##field##_20; name[21] = &dut->io_##field##_21;     \
    name[22] = &dut->io_##field##_22; name[23] = &dut->io_##field##_23;     \
    name[24] = &dut->io_##field##_24; name[25] = &dut->io_##field##_25;     \
    name[26] = &dut->io_##field##_26; name[27] = &dut->io_##field##_27;     \
    name[28] = &dut->io_##field##_28; name[29] = &dut->io_##field##_29;     \
    name[30] = &dut->io_##field##_30; name[31] = &dut->io_##field##_31;     \
  } while (0)

static void initPointers() {
  PTRS(uregs, req_bits_u);
  PTRS(vregs, req_bits_v);
  PTRS(lregs, req_bits_lod);
  PTRS(dregs, req_bits_dref);
  PTRS(drcregs, req_bits_drefRc);
  PTRS(gxuregs, req_bits_dxu);
  PTRS(gxvregs, req_bits_dxv);
  PTRS(gyuregs, req_bits_dyu);
  PTRS(gyvregs, req_bits_dyv);
  PTRS(dxwregs, req_bits_dxw);
  PTRS(dywregs, req_bits_dyw);
  PTRS(rregs, resp_bits_r);
  PTRS(gregs, resp_bits_g);
  PTRS(bregs, resp_bits_b);
  PTRS(aregs, resp_bits_a);
  PTRS(layregs, req_bits_layer);
  PTRS(zregs, req_bits_z);
  PTRS(breqs, req_bits_bias);
}

struct Sample {
  bool fault = false;
  uint8_t code = 0;
  uint32_t mask = 0;
  uint32_t r[32]{}, g[32]{}, b[32]{}, a[32]{};
};

static Sample runTmu(bool tld, uint64_t descAddr, uint32_t mask,
                     const uint32_t u[32], const uint32_t v[32],
                     uint64_t maxCycles = 200000, bool txl = false,
                     const uint32_t *lod = nullptr,
                     const uint32_t *dref = nullptr,
                     bool grad = false,
                     const uint32_t *dxu = nullptr,
                     const uint32_t *dxv = nullptr,
                     const uint32_t *dyu = nullptr,
                     const uint32_t *dyv = nullptr,
                     const uint32_t *layer = nullptr,
                     const uint32_t *z = nullptr,
                     bool cubeGrad = false,
                     const uint32_t *dxw = nullptr,
                     const uint32_t *dyw = nullptr,
                     const uint32_t *tldLod = nullptr) {
  dut->io_req_valid = 1;
  dut->io_req_bits_tld = tld;
  dut->io_req_bits_txl = txl;
  dut->io_req_bits_grad = grad;
  dut->io_req_bits_cubeGrad = cubeGrad;
  dut->io_req_bits_descAddr = descAddr;
  dut->io_req_bits_laneMask = mask;
  for (int l = 0; l < 32; l++) {
    *uregs[l] = u[l];
    *vregs[l] = v[l];
    *lregs[l] = lod ? lod[l] : 0;
    *dregs[l] = dref ? dref[l] : 0;
    *drcregs[l] = dref ? dref[l] : 0;
    *gxuregs[l] = dxu ? dxu[l] : 0;
    *gxvregs[l] = dxv ? dxv[l] : 0;
    *gyuregs[l] = dyu ? dyu[l] : 0;
    *gyvregs[l] = dyv ? dyv[l] : 0;
    *dxwregs[l] = dxw ? dxw[l] : 0;
    *dywregs[l] = dyw ? dyw[l] : 0;
    *layregs[l] = layer ? layer[l] : 0;
    *zregs[l] = z ? z[l] : 0;
    *breqs[l] = tldLod ? tldLod[l] : 0;
  }
  dut->io_resp_ready = 1;
  bool fired = false;
  Sample s;
  while (cycles < maxCycles) {
    dut->io_mem_req_ready = 1;
    memInputs();
    if (!fired) {
      dut->io_req_valid = 1;
      dut->io_req_bits_tld = tld;
      dut->io_req_bits_txl = txl;
      dut->io_req_bits_grad = grad;
      dut->io_req_bits_cubeGrad = cubeGrad;
      dut->io_req_bits_descAddr = descAddr;
      dut->io_req_bits_laneMask = mask;
      for (int l = 0; l < 32; l++) {
        *uregs[l] = u[l]; *vregs[l] = v[l];
        *lregs[l] = lod ? lod[l] : 0;
        *dregs[l] = dref ? dref[l] : 0;
        *drcregs[l] = dref ? dref[l] : 0;
        *gxuregs[l] = dxu ? dxu[l] : 0;
        *gxvregs[l] = dxv ? dxv[l] : 0;
        *gyuregs[l] = dyu ? dyu[l] : 0;
        *gyvregs[l] = dyv ? dyv[l] : 0;
        *dxwregs[l] = dxw ? dxw[l] : 0;
        *dywregs[l] = dyw ? dyw[l] : 0;
        *layregs[l] = layer ? layer[l] : 0;
        *zregs[l] = z ? z[l] : 0;
        *breqs[l] = tldLod ? tldLod[l] : 0;
      }
    } else {
      dut->io_req_valid = 0;
    }
    dut->clock = 0;
    dut->eval();
    bool reqFire = dut->io_req_valid && dut->io_req_ready;
    bool respFire = dut->io_resp_valid && dut->io_resp_ready;
    bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
    bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
    uint64_t memAddr = dut->io_mem_req_bits_addr;
    if (respFire) {
      s.fault = dut->io_resp_bits_fault;
      s.code = dut->io_resp_bits_faultCode;
      s.mask = dut->io_resp_bits_laneMask;
      for (int l = 0; l < 32; l++) {
        s.r[l] = *rregs[l]; s.g[l] = *gregs[l];
        s.b[l] = *bregs[l]; s.a[l] = *aregs[l];
      }
    }
    dut->clock = 1;
    dut->eval();
    cycles++;
    memAfterEdge(memFire, memAddr, memRespFire);
    if (reqFire) fired = true;
    if (respFire) return s;
  }
  std::printf("FAIL texture request timed out\n");
  failures++;
  return s;
}

static void expectLaneExact(const char *name, const Sample &s, uint32_t lane,
                            uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  bool ok = s.r[lane] == f2b(r / 255.0f) &&
            s.g[lane] == f2b(g / 255.0f) &&
            s.b[lane] == f2b(b / 255.0f) &&
            s.a[lane] == f2b(a / 255.0f);
  if (!ok) {
    std::printf("FAIL %s lane %u: got (%08x %08x %08x %08x) want "
                "rgba(%u,%u,%u,%u)\n", name, lane, s.r[lane], s.g[lane],
                s.b[lane], s.a[lane], r, g, b, a);
  }
  check(ok, name);
}

static void runModelCase(const char *name, const Desc &d, bool tld,
                         bool bilinear, uint32_t mask, const uint32_t u[32],
                         const uint32_t v[32], bool txl = false,
                         const uint32_t *lod = nullptr,
                         const uint32_t *dref = nullptr,
                         bool grad = false,
                         const uint32_t *dxu = nullptr,
                         const uint32_t *dxv = nullptr,
                         const uint32_t *dyu = nullptr,
                         const uint32_t *dyv = nullptr,
                         const uint32_t *layer = nullptr,
                         const uint32_t *z = nullptr,
                         bool cubeGrad = false,
                         const uint32_t *dxw = nullptr,
                         const uint32_t *dyw = nullptr,
                         const uint32_t *tldLod = nullptr) {
  Sample got = runTmu(tld, 0x900, mask, u, v, 200000, txl, lod, dref,
                      grad, dxu, dxv, dyu, dyv, layer, z, cubeGrad, dxw, dyw,
                      tldLod);
  check(!got.fault, name);
  const int op = tld ? 3 : (txl ? 1 : (cubeGrad ? 9 : (grad ? 6 : 0)));
  bool all = true;
  for (int l = 0; l < 32; l++) {
    if (!(mask & (1u << l))) continue;
    auto want = modelSample(d, op, bilinear, u[l], v[l], lod ? lod[l] : 0,
                            dref ? dref[l] : 0,
                            dxu ? dxu[l] : 0, dxv ? dxv[l] : 0,
                            dyu ? dyu[l] : 0, dyv ? dyv[l] : 0,
                            layer ? layer[l] : 0, z ? z[l] : 0,
                            dxw ? dxw[l] : 0, dyw ? dyw[l] : 0,
                            tldLod ? tldLod[l] : 0);
    if (got.r[l] != want[0] || got.g[l] != want[1] ||
        got.b[l] != want[2] || got.a[l] != want[3]) {
      std::printf("FAIL %s lane %d: got (%08x %08x %08x %08x) want "
                  "(%08x %08x %08x %08x)\n", name, l,
                  got.r[l], got.g[l], got.b[l], got.a[l],
                  want[0], want[1], want[2], want[3]);
      all = false;
      break;
    }
  }
  check(all, name);
}

static void pulseInvalidate() {
  dut->io_invalidate = 1;
  memInputs();
  dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval();
  cycles++;
  dut->io_invalidate = 0;
}


// ------------------------------------------------------------ YCbCr model
// Independent fixed-point contract for the bounded multi-planar YCbCr TMU
// path (internal format IDs 96..119; 8/10/12/16-bit samples).
static bool yc_packed(uint32_t fmt) { return fmt >= 167 && fmt <= 174; }
static bool yc_packed_b(uint32_t fmt) {
  return fmt == 168 || fmt == 170 || fmt == 172 || fmt == 174;
}
static uint32_t yc_bits(uint32_t fmt) {
  if (yc_packed(fmt)) {
    if (fmt <= 168) return 8;
    if (fmt <= 170) return 10;
    if (fmt <= 172) return 12;
    return 16;
  }
  if ((fmt >= 102 && fmt <= 106) || fmt == 117) return 10;
  if ((fmt >= 107 && fmt <= 111) || fmt == 118) return 12;
  if ((fmt >= 112 && fmt <= 116) || fmt == 119) return 16;
  return 8;
}
static uint32_t yc_bps(uint32_t fmt) { return yc_bits(fmt) == 8 ? 1 : 2; }
static uint32_t yc_geo(uint32_t fmt) {
  if (yc_packed(fmt)) return 0;
  if (fmt <= 101) return fmt;
  if (fmt >= 117 && fmt <= 119) return 101;
  if (fmt <= 106) return fmt - 6;
  if (fmt <= 111) return fmt - 11;
  return fmt - 16;
}
static bool yc_3plane(uint32_t fmt) {
  if (yc_packed(fmt)) return false;
  uint32_t g = yc_geo(fmt);
  return g >= 98 && g <= 100;
}
static bool yc_xsub(uint32_t fmt) {
  if (yc_packed(fmt)) return true;
  uint32_t g = yc_geo(fmt);
  return g >= 96 && g <= 99;
}
static bool yc_ysub(uint32_t fmt) {
  if (yc_packed(fmt)) return false;
  uint32_t g = yc_geo(fmt);
  return g == 96 || g == 98;
}
static uint32_t yc_decode(uint32_t fmt, uint32_t word) {
  uint32_t bits = yc_bits(fmt);
  if (bits == 8) return word & 0xffu;
  uint32_t shift = 16 - bits;
  return (word >> shift) & ((1u << bits) - 1u);
}
static uint32_t yc_bilinear_q16(uint32_t a00, uint32_t a10, uint32_t a01,
                                uint32_t a11, uint32_t tx, uint32_t ty,
                                uint32_t bits) {
  const uint64_t invx = 65536 - tx, invy = 65536 - ty;
  const uint64_t h0 = uint64_t(a00) * invx + uint64_t(a10) * tx;
  const uint64_t h1 = uint64_t(a01) * invx + uint64_t(a11) * tx;
  const uint64_t v = h0 * invy + h1 * ty;
  if (bits == 8) return uint32_t((v + (1ull << 31)) >> 32) << 16;
  return uint32_t((v + (1ull << 15)) >> 16);
}
static uint32_t yc_q16_f32(int32_t q) {
  const uint32_t sign = q < 0 ? 0x80000000u : 0u;
  const uint32_t mag = q < 0 ? uint32_t(-int64_t(q)) : uint32_t(q);
  if (mag == 0) return 0;
  int msb = 31;
  for (uint32_t t = mag; (t & 0x80000000u) == 0; t <<= 1) --msb;
  return sign | (uint32_t(127 + msb - 16) << 23) |
         (uint32_t((uint64_t(mag) << (23 - msb)) & 0x7fffffu));
}
static uint32_t yc_unorm_f32_q16(uint32_t v_q16, uint32_t bits) {
  const uint32_t maxv = bits >= 16 ? 65535u : ((1u << bits) - 1u);
  const uint64_t den = uint64_t(maxv) << 16;
  if (v_q16 == 0) return 0;
  if (uint64_t(v_q16) >= den) return 0x3f800000u;
  auto msb64 = [](uint64_t x) {
    int m = 63;
    for (uint64_t t = x; (t & 0x8000000000000000ull) == 0; t <<= 1) --m;
    return m;
  };
  const int mv = msb64(v_q16), md = msb64(den);
  int k = 23 + md - mv;
  uint64_t num = uint64_t(v_q16) << k;
  if (num < (den << 23)) { num <<= 1; ++k; }
  uint64_t q = num / den;
  const uint64_t rem = num % den;
  if (rem * 2 > den || (rem * 2 == den && (q & 1))) ++q;
  uint32_t exp = uint32_t(150 - k);
  if (q >= (1ull << 24)) { q >>= 1; ++exp; }
  return (exp << 23) | (uint32_t(q) & 0x7fffffu);
}
static void yc_convert_q16(uint32_t config, uint32_t bits, uint32_t y,
                           uint32_t cb, uint32_t cr, uint32_t out[4]) {
  const uint32_t maxv = bits >= 16 ? 65535u : ((1u << bits) - 1u);
  const uint32_t maxQ = maxv << 16;
  const uint32_t model = config & 7u;
  const bool narrow = (config & (1u << 3)) != 0;
  const uint32_t raw[4] = {cr, y, cb, maxQ};
  auto swz = [&](uint32_t code, uint32_t ident) -> uint32_t {
    if (code == 0) return raw[ident];
    switch (code) {
      case 1: return 0;
      case 2: return maxQ;
      case 3: return raw[0];
      case 4: return raw[1];
      case 5: return raw[2];
      case 6: return raw[3];
      default: return 0;
    }
  };
  uint32_t code_a = (config >> 17) & 7u;
  if (code_a == 0 && (config & (1u << 7))) code_a = 1;
  const uint32_t sr = swz((config >> 8) & 7u, 0);
  const uint32_t sg = swz((config >> 11) & 7u, 1);
  const uint32_t sb = swz((config >> 14) & 7u, 2);
  const uint32_t sa = [&](uint32_t code) -> uint32_t {
    if (code == 0) return maxQ;
    switch (code) {
      case 1: return 0;
      case 2: return maxQ;
      case 3: return raw[0];
      case 4: return raw[1];
      case 5: return raw[2];
      case 6: return raw[3];
      default: return 0;
    }
  }(code_a);
  if (model == 0) {
    out[0] = yc_unorm_f32_q16(sr, bits);
    out[1] = yc_unorm_f32_q16(sg, bits);
    out[2] = yc_unorm_f32_q16(sb, bits);
    out[3] = yc_unorm_f32_q16(sa, bits);
    return;
  }
  auto clamp = [](int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  };
  const uint32_t scale = 1u << (bits - 8);
  const int64_t full_span = int64_t((1ull << bits) - 1ull);
  const int64_t span_y = narrow ? 219ll * scale : full_span;
  const int64_t span_c = narrow ? 224ll * scale : full_span;
  const int64_t k_y = int64_t(0x100000000ull / uint64_t(span_y));
  const int64_t k_c = int64_t(0x100000000ull / uint64_t(span_c));
  const int64_t off_y = narrow ? 16ll * scale : 0ll;
  const int64_t off_c = 1ll << (bits - 1);
  auto expand = [&](uint32_t s, int64_t off, int64_t k) -> int64_t {
    return ((int64_t(s) - (off << 16)) * k) >> 32;
  };
  int64_t yq = clamp(expand(sg, off_y, k_y), 0, 65536);
  int64_t cbq = clamp(expand(sb, off_c, k_c), -32768, 32768);
  int64_t crq = clamp(expand(sr, off_c, k_c), -32768, 32768);
  if (model == 1) {
    out[0] = yc_q16_f32(int32_t(crq));
    out[1] = yc_q16_f32(int32_t(yq));
    out[2] = yc_q16_f32(int32_t(cbq));
    out[3] = yc_unorm_f32_q16(sa, bits);
    return;
  }
  int64_t rcr, gcb, gcr, bcb;
  if (model == 3) {
    rcr = 91881; gcb = -22553; gcr = -46802; bcb = 116130;
  } else if (model == 2) {
    rcr = 103206; gcb = -12276; gcr = -30679; bcb = 121609;
  } else {
    rcr = 96639; gcb = -10784; gcr = -37444; bcb = 123299;
  }
  const int64_t rq = clamp(yq + ((rcr * crq) >> 16), 0, 65536);
  const int64_t gq = clamp(yq + ((gcb * cbq) >> 16) +
                               ((gcr * crq) >> 16), 0, 65536);
  const int64_t bq = clamp(yq + ((bcb * cbq) >> 16), 0, 65536);
  out[0] = yc_q16_f32(int32_t(rq));
  out[1] = yc_q16_f32(int32_t(gq));
  out[2] = yc_q16_f32(int32_t(bq));
  out[3] = yc_unorm_f32_q16(sa, bits);
}
static uint32_t yc_config(uint32_t model, bool narrow, bool xcos, bool ycos,
                          bool chroma_lin, uint32_t swz_a = 0) {
  uint32_t cw = model & 7u;
  if (narrow) cw |= 1u << 3;
  if (xcos) cw |= 1u << 4;
  if (ycos) cw |= 1u << 5;
  if (chroma_lin) cw |= 1u << 6;
  if (swz_a == 1) cw |= 1u << 7;
  cw |= (swz_a & 7u) << 17;
  return cw;
}
static std::array<uint32_t, 4> modelYcbcr(const Desc &d, uint32_t uBits,
                                          uint32_t vBits) {
  const uint32_t fmt = d.format;
  const uint32_t bits = yc_bits(fmt);
  const uint32_t bps = yc_bps(fmt);
  const uint32_t w = d.width, h = d.height;
  const bool packed = yc_packed(fmt);
  const bool packed_b = yc_packed_b(fmt);
  const bool xsub = yc_xsub(fmt), ysub = yc_ysub(fmt);
  const bool p3 = yc_3plane(fmt);
  const uint32_t cw = xsub ? w / 2 : w;
  const uint32_t ch = ysub ? h / 2 : h;
  const uint32_t block_bytes = packed ? 4u * bps : 0u;
  const uint32_t config = d.mipStride;
  const bool chroma_lin = (config & (1u << 6)) != 0;
  const bool xcos = (config & (1u << 4)) != 0;
  const bool ycos = (config & (1u << 5)) != 0;
  const bool luma_lin = (d.filter & 1u) != 0 ||
                        ((d.filter & 0x100u) != 0 && (d.filter & 2u) != 0);
  float fu = 0.0f, fv = 0.0f;
  std::memcpy(&fu, &uBits, 4);
  std::memcpy(&fv, &vBits, 4);
  auto q16Yc = [&](float x) -> uint32_t {
    const uint32_t floorQ = q16_clamped(x);
    if (bits == 8 || std::isnan(x) || x <= 0.0f || x >= 1.0f) return floorQ;
    return static_cast<uint32_t>(
        std::min(65536.0, std::floor(double(x) * 65536.0 + 0.5)));
  };
  const uint32_t qu = q16Yc(fu), qv = q16Yc(fv);
  const uint64_t luma_u = uint64_t(qu) * w;
  const uint64_t luma_v = uint64_t(qv) * h;
  const uint64_t p1 = (uint64_t(d.pitch) * h + 63ull) & ~63ull;
  const uint64_t p1_bytes = uint64_t(cw) * ch * bps;
  const uint64_t p2 = p3 ? ((p1 + p1_bytes + 63ull) & ~63ull) : 0ull;
  const uint64_t p1base = packed ? d.base : d.base + p1;
  const uint64_t p2base = packed ? d.base : d.base + p2;
  auto readRawWord = [&](uint64_t a) -> uint32_t {
    if (bps == 1) return mem[a];
    return uint32_t(mem[a]) | (uint32_t(mem[a + 1]) << 8);
  };
  auto readWord = [&](uint64_t base, uint32_t x, uint32_t y, uint32_t pitch)
      -> uint32_t {
    return readRawWord(base + uint64_t(y) * pitch + uint64_t(x) * bps);
  };
  auto readLuma = [&](uint32_t x, uint32_t y) -> uint32_t {
    if (packed) {
      const uint32_t word_idx = (x & 1u ? 2u : 0u) + (packed_b ? 1u : 0u);
      const uint64_t a = d.base + uint64_t(y) * d.pitch +
                         uint64_t(x >> 1) * block_bytes +
                         uint64_t(word_idx) * bps;
      return yc_decode(fmt, readRawWord(a));
    }
    return yc_decode(fmt, readWord(d.base, x, y, d.pitch));
  };
  auto clampIdx = [](int64_t i, uint32_t n) -> uint32_t {
    if (i < 0) i = 0;
    if (uint64_t(i) >= n) i = n - 1;
    return uint32_t(i);
  };
  uint32_t yraw = 0;
  if (!luma_lin) {
    const uint32_t x = clampIdx(int64_t(luma_u >> 16), w);
    const uint32_t y = clampIdx(int64_t(luma_v >> 16), h);
    yraw = readLuma(x, y) << 16;
  } else {
    const int64_t fx = int64_t(luma_u) - 32768;
    const int64_t fy = int64_t(luma_v) - 32768;
    const int64_t x0 = fx >> 16, y0 = fy >> 16;
    const uint32_t tx = uint32_t(fx) & 0xffffu;
    const uint32_t ty = uint32_t(fy) & 0xffffu;
    const uint32_t ix0 = clampIdx(x0, w), ix1 = clampIdx(x0 + 1, w);
    const uint32_t iy0 = clampIdx(y0, h), iy1 = clampIdx(y0 + 1, h);
    yraw = yc_bilinear_q16(
        readLuma(ix0, iy0), readLuma(ix1, iy0),
        readLuma(ix0, iy1), readLuma(ix1, iy1), tx, ty, bits);
  }
  const uint64_t chroma_u =
      xsub ? ((luma_u + (xcos ? 32768ull : 0ull)) >> 1) : luma_u;
  const uint64_t chroma_v =
      ysub ? ((luma_v + (ycos ? 32768ull : 0ull)) >> 1) : luma_v;
  auto readChroma = [&](uint32_t x, uint32_t y, uint32_t *cb,
                        uint32_t *cr) {
    if (packed) {
      const uint64_t a = d.base + uint64_t(y) * d.pitch +
                         uint64_t(x) * block_bytes;
      auto blockWord = [&](uint32_t word_idx) -> uint32_t {
        const uint64_t off = uint64_t(word_idx) * bps;
        const uint32_t raw = uint32_t(mem[a + off]) |
            (bps == 2 ? uint32_t(mem[a + off + 1]) << 8 : 0u);
        return yc_decode(fmt, raw);
      };
      *cb = blockWord(packed_b ? 0u : 1u);
      *cr = blockWord(packed_b ? 2u : 3u);
      return;
    }
    if (p3) {
      const uint32_t cp = cw * bps;
      *cb = yc_decode(fmt, readWord(p1base, x, y, cp));
      *cr = yc_decode(fmt, readWord(p2base, x, y, cp));
      return;
    }
    const uint32_t cp = cw * 2 * bps;
    const uint64_t a = p1base + uint64_t(y) * cp + uint64_t(x) * 2 * bps;
    uint32_t low = 0, high = 0;
    if (bps == 1) {
      low = mem[a];
      high = mem[a + 1];
    } else {
      low = uint32_t(mem[a]) | (uint32_t(mem[a + 1]) << 8);
      high = uint32_t(mem[a + 2]) | (uint32_t(mem[a + 3]) << 8);
    }
    *cb = yc_decode(fmt, low);
    *cr = yc_decode(fmt, high);
  };
  uint32_t cbr = 0, crr = 0;
  if (!chroma_lin) {
    const uint32_t x = clampIdx(int64_t(chroma_u >> 16), cw);
    const uint32_t y = clampIdx(int64_t(chroma_v >> 16), ch);
    readChroma(x, y, &cbr, &crr);
    cbr <<= 16;
    crr <<= 16;
  } else {
    const int64_t fx = int64_t(chroma_u) - 32768;
    const int64_t fy = int64_t(chroma_v) - 32768;
    const int64_t x0 = fx >> 16, y0 = fy >> 16;
    const uint32_t tx = uint32_t(fx) & 0xffffu;
    const uint32_t ty = uint32_t(fy) & 0xffffu;
    const uint32_t ix0 = clampIdx(x0, cw), ix1 = clampIdx(x0 + 1, cw);
    const uint32_t iy0 = clampIdx(y0, ch), iy1 = clampIdx(y0 + 1, ch);
    uint32_t cb00, cr00, cb10, cr10, cb01, cr01, cb11, cr11;
    readChroma(ix0, iy0, &cb00, &cr00);
    readChroma(ix1, iy0, &cb10, &cr10);
    readChroma(ix0, iy1, &cb01, &cr01);
    readChroma(ix1, iy1, &cb11, &cr11);
    cbr = yc_bilinear_q16(cb00, cb10, cb01, cb11, tx, ty, bits);
    crr = yc_bilinear_q16(cr00, cr10, cr01, cr11, tx, ty, bits);
  }
  uint32_t out[4];
  yc_convert_q16(config, bits, yraw, cbr, crr, out);
  return {out[0], out[1], out[2], out[3]};
}

static void putBytes(uint64_t a, const uint8_t *b, uint32_t n) {
  for (uint32_t i = 0; i < n; i++) mem[a + i] = b[i];
}

static void testGenericFormats() {
  // Additive generic descriptor IDs 128..166: MSAA sample fetch (4x/8x),
  // uncompressed block-texel view fetch/sampling and loud bounded negatives.
  Desc d;
  d.base = 0x20000;
  d.width = 2;
  d.height = 2;
  d.mipCount = 1;
  d.wrapU = 0;
  d.wrapV = 0;
  d.flags = 0;
  d.layerCount = 0;
  d.mipStride = 0;

  // 4x RGBA16F MSAA: pitch = width * 8 * 4 = 64.
  d.pitch = 64;
  d.layerCount = 4;
  d.format = 144;
  for (uint32_t y = 0; y < 2; y++)
    for (uint32_t x = 0; x < 2; x++)
      for (uint32_t sm = 0; sm < 4; sm++) {
        uint16_t h[4] = {
            static_cast<uint16_t>(0x3C00u + x),
            static_cast<uint16_t>(0x4000u + y),
            static_cast<uint16_t>(0x3800u + sm),
            static_cast<uint16_t>(0x3C00u + 3u)};
        putBytes(d.base + y * d.pitch + (x * 4 + sm) * 8,
                 reinterpret_cast<const uint8_t *>(h), 8);
      }
  writeDesc(0x900, d);
  pulseInvalidate();
  uint32_t u[32]{}, v[32]{}, lyr[32]{};
  for (int l = 0; l < 4; l++) {
    u[l] = 0; v[l] = 0; lyr[l] = static_cast<uint32_t>(l);
  }
  Sample ms = runTmu(true, 0x900, 0xf, u, v, 200000, false, nullptr,
                     nullptr, false, nullptr, nullptr, nullptr, nullptr,
                     lyr);
  check(!ms.fault, "generic RGBA16F 4x MSAA TLD accepted");
  bool ms_ok = true;
  for (int l = 0; l < 4; l++) {
    const uint16_t hs[4] = {0x3C00u, 0x4000u, static_cast<uint16_t>(
                                0x3800u + l), 0x3C03u};
    const uint32_t want[4] = {
        aurora::tex::astc_half_to_f32(hs[0]),
        aurora::tex::astc_half_to_f32(hs[1]),
        aurora::tex::astc_half_to_f32(hs[2]),
        aurora::tex::astc_half_to_f32(hs[3])};
    if (ms.r[l] != want[0] || ms.g[l] != want[1] ||
        ms.b[l] != want[2] || ms.a[l] != want[3])
      ms_ok = false;
  }
  check(ms_ok, "generic RGBA16F 4x MSAA TLD selects each sample exactly");

  // 4x R32G32_SFLOAT MSAA pixel (1,1) sample 2; B defaults 0, A defaults 1.
  d.pitch = 64;
  d.layerCount = 4;
  d.format = 150;
  float rf2[2] = {1.5f, -2.25f};
  putBytes(d.base + 1 * d.pitch + (1 * 4 + 2) * 8,
           reinterpret_cast<const uint8_t *>(rf2), 8);
  writeDesc(0x900, d);
  pulseInvalidate();
  u[0] = 1; v[0] = 1; lyr[0] = 2;
  Sample r32 = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                      nullptr, false, nullptr, nullptr, nullptr, nullptr,
                      lyr);
  check(!r32.fault && r32.r[0] == f2b(rf2[0]) && r32.g[0] == f2b(rf2[1]) &&
            r32.b[0] == 0 && r32.a[0] == f2b(1.0f),
        "generic R32G32_SFLOAT 4x MSAA TLD defaults absent B/A");

  // 4x A2B10G10R10_UNORM MSAA: packed 10/10/10/2 UNORM decode.
  d.pitch = 32;
  d.layerCount = 4;
  d.format = 134;
  const uint32_t packed = (2u << 30) | (0x155u << 20) | (0x200u << 10) |
                          0x3FFu;
  putBytes(d.base + 0 * d.pitch + (1 * 4 + 1) * 4,
           reinterpret_cast<const uint8_t *>(&packed), 4);
  writeDesc(0x900, d);
  pulseInvalidate();
  u[0] = 1; v[0] = 0; lyr[0] = 1;
  Sample ap = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                     nullptr, false, nullptr, nullptr, nullptr, nullptr,
                     lyr);
  check(!ap.fault && ap.r[0] == f2b(1.0f) &&
            ap.g[0] == f2b(static_cast<float>(
                       static_cast<double>(0x200) / 1023.0)) &&
            ap.b[0] == f2b(static_cast<float>(
                       static_cast<double>(0x155) / 1023.0)) &&
            ap.a[0] == f2b(static_cast<float>(
                       static_cast<double>(2) / 3.0)),
        "generic A2B10G10R10_UNORM MSAA TLD decode exact");

  // 4x R8G8_SINT MSAA: sign-extended channels and absent defaults.
  d.pitch = 16;
  d.layerCount = 4;
  d.format = 133;
  uint8_t rg[4] = {0xff, 0x80, 0, 0};
  putBytes(d.base + 1 * d.pitch + (0 * 4 + 3) * 2, rg, 2);
  writeDesc(0x900, d);
  pulseInvalidate();
  u[0] = 0; v[0] = 1; lyr[0] = 3;
  Sample si = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                     nullptr, false, nullptr, nullptr, nullptr, nullptr,
                     lyr);
  check(!si.fault && si.r[0] == 0xFFFFFFFFu && si.g[0] == 0xFFFFFF80u &&
            si.b[0] == 0 && si.a[0] == 1,
        "generic R8G8_SINT MSAA TLD sign-extends channels");

  // Uncompressed block-texel view sampling: 2x2 block grid, 16-byte RGBA32F.
  d.base = 0x30000;
  d.width = 2;
  d.height = 2;
  d.pitch = 32;
  d.layerCount = 0;
  d.mipCount = 1;
  d.format = 153;
  for (uint32_t t = 0; t < 4; t++) {
    float fv[4] = {static_cast<float>(t + 1), static_cast<float>(t) * 0.5f,
                   1.0f / static_cast<float>(t + 2), 4.0f - t};
    putBytes(d.base + (t / 2) * d.pitch + (t % 2) * 16,
             reinterpret_cast<const uint8_t *>(fv), 16);
  }
  writeDesc(0x900, d);
  pulseInvalidate();
  float uv[4][2] = {{0.25f, 0.25f}, {0.75f, 0.25f},
                    {0.25f, 0.75f}, {0.75f, 0.75f}};
  for (int l = 0; l < 4; l++) {
    u[l] = 0;
    v[l] = 0;
    std::memcpy(&u[l], &uv[l][0], 4);
    std::memcpy(&v[l], &uv[l][1], 4);
  }
  Sample bv = runTmu(false, 0x900, 0xf, u, v);
  bool bv_ok = !bv.fault;
  for (int l = 0; l < 4 && bv_ok; l++) {
    float fv[4] = {static_cast<float>(l + 1),
                   static_cast<float>(l) * 0.5f,
                   1.0f / static_cast<float>(l + 2), 4.0f - l};
    if (bv.r[l] != f2b(fv[0]) || bv.g[l] != f2b(fv[1]) ||
        bv.b[l] != f2b(fv[2]) || bv.a[l] != f2b(fv[3]))
      bv_ok = false;
  }
  check(bv_ok, "generic RGBA32F block-texel TEX nearest exact");

  // Block-texel TLD fetch on R32G32_UINT raw blocks.
  d.base = 0x31000;
  d.width = 2;
  d.height = 2;
  d.pitch = 16;
  d.format = 148;
  uint32_t raw2[2] = {0x11223344u, 0xAABBCCDDu};
  putBytes(d.base + 1 * d.pitch + 1 * 8,
           reinterpret_cast<const uint8_t *>(raw2), 8);
  writeDesc(0x900, d);
  pulseInvalidate();
  u[0] = 1; v[0] = 1;
  Sample tl = runTmu(true, 0x900, 0x1, u, v);
  check(!tl.fault && tl.r[0] == raw2[0] && tl.g[0] == raw2[1] &&
            tl.b[0] == 0 && tl.a[0] == 1,
        "generic R32G32_UINT block-texel TLD fetch exact");

  // CLAMP_TO_BORDER white/transparent on generic float sampling.
  d.base = 0x30000;
  d.width = 2; d.height = 2; d.pitch = 32; d.format = 153;
  d.wrapU = 3; d.wrapV = 3; d.flags = 2u << 2;
  writeDesc(0x900, d);
  pulseInvalidate();
  float outu = -0.25f, outv = 0.5f;
  u[0] = 0; v[0] = 0;
  std::memcpy(&u[0], &outu, 4);
  std::memcpy(&v[0], &outv, 4);
  Sample bw = runTmu(false, 0x900, 0x1, u, v);
  check(!bw.fault && bw.r[0] == f2b(1.0f) && bw.g[0] == f2b(1.0f) &&
            bw.b[0] == f2b(1.0f) && bw.a[0] == f2b(1.0f),
        "generic float CLAMP_TO_BORDER white returns 1.0 channels");
  d.flags = 0;
  writeDesc(0x900, d);
  pulseInvalidate();
  Sample bt = runTmu(false, 0x900, 0x1, u, v);
  check(!bt.fault && bt.r[0] == 0 && bt.g[0] == 0 && bt.b[0] == 0 &&
            bt.a[0] == 0,
        "generic float CLAMP_TO_BORDER transparent black returns zero");

  // Bounded negatives: unsupported generic descriptor forms fault code 1.
  Desc gb = d;
  gb.wrapU = 0; gb.wrapV = 0; gb.flags = 0;
  gb.filter = 1;  // linear filtering is RefBackend-only for generic IDs
  writeDesc(0x900, gb);
  pulseInvalidate();
  Sample gn1 = runTmu(false, 0x900, 0x1, u, v);
  check(gn1.fault && gn1.code == 1, "generic linear filter faults code 1");
  gb.filter = 0;
  gb.flags = 1u << 7;
  gb.layerCount = 0;
  writeDesc(0x900, gb);
  pulseInvalidate();
  Sample gn2 = runTmu(false, 0x900, 0x1, u, v);
  check(gn2.fault && gn2.code == 1,
        "generic array layer count 0 faults code 1");
  gb.flags = 0; gb.layerCount = 0; gb.mipCount = 2;
  writeDesc(0x900, gb);
  pulseInvalidate();
  Sample gn3 = runTmu(false, 0x900, 0x1, u, v);
  check(gn3.fault && gn3.code == 1, "generic multi-mip faults code 1");
  gb.mipCount = 1; gb.format = 175;
  writeDesc(0x900, gb);
  pulseInvalidate();
  Sample gn4 = runTmu(false, 0x900, 0x1, u, v);
  check(gn4.fault && gn4.code == 1, "generic format 175 faults code 1");
  gb.format = 153;
  gb.pitch = 33;
  writeDesc(0x900, gb);
  pulseInvalidate();
  Sample gn5 = runTmu(false, 0x900, 0x1, u, v);
  check(gn5.fault && gn5.code == 1, "generic unaligned rowPitch faults code 1");
  gb.pitch = 32; gb.base = 0x30001;
  writeDesc(0x900, gb);
  pulseInvalidate();
  Sample gn6 = runTmu(false, 0x900, 0x1, u, v);
  check(gn6.fault && gn6.code == 1, "generic unaligned base faults code 1");
  // Additional single-texel generic layouts: packed 565/1555, R8/R16/R32.
  {
    struct SingleCase {
      uint32_t fmt, bpp;
      uint8_t bytes[8];
      uint32_t want[4];
    };
    const SingleCase singles[] = {
        {128, 2, {0x47, 0xAD, 0, 0},  // R=21 G=42 B=7
         {f2b(static_cast<float>(21.0 / 31.0)),
          f2b(static_cast<float>(42.0 / 63.0)),
          f2b(static_cast<float>(7.0 / 31.0)), f2b(1.0f)}},
        {129, 2, {0x39, 0xC5, 0, 0},  // A1R5G5B5: A1 R17 G9 B25
         {f2b(static_cast<float>(17.0 / 31.0)),
          f2b(static_cast<float>(9.0 / 31.0)),
          f2b(static_cast<float>(25.0 / 31.0)), f2b(1.0f)}},
        {130, 1, {0xAB, 0, 0, 0}, {0xABu, 0, 0, 1u}},
        {138, 2, {0x00, 0x3E, 0, 0},
         {aurora::tex::astc_half_to_f32(0x3E00u), 0, 0, f2b(1.0f)}},
        {145, 4, {0xEF, 0xCD, 0xAB, 0x89},
         {0x89ABCDEFu, 0, 0, 1u}},
        // Mandatory UNORM/SNORM additive IDs 154..163.
        {154, 1, {0x80, 0, 0, 0, 0, 0, 0, 0},
         {snorm_ref_bits(0x80u, 8), 0, 0, f2b(1.0f)}},
        {154, 1, {0x40, 0, 0, 0, 0, 0, 0, 0},
         {snorm_ref_bits(0x40u, 8), 0, 0, f2b(1.0f)}},
        {154, 1, {0xFF, 0, 0, 0, 0, 0, 0, 0},
         {snorm_ref_bits(0xFFu, 8), 0, 0, f2b(1.0f)}},
        {155, 2, {0x40, 0xBF, 0, 0, 0, 0, 0, 0},
         {unorm_ref_bits(0x40u, 8), unorm_ref_bits(0xBFu, 8), 0,
          f2b(1.0f)}},
        {156, 2, {0xC0, 0x20, 0, 0, 0, 0, 0, 0},
         {snorm_ref_bits(0xC0u, 8), snorm_ref_bits(0x20u, 8), 0,
          f2b(1.0f)}},
        {157, 4, {0x80, 0x7F, 0x40, 0xC0, 0, 0, 0, 0},
         {snorm_ref_bits(0x80u, 8), snorm_ref_bits(0x7Fu, 8),
          snorm_ref_bits(0x40u, 8), snorm_ref_bits(0xC0u, 8)}},
        {158, 2, {0x00, 0x80, 0, 0, 0, 0, 0, 0},
         {unorm_ref_bits(0x8000u, 16), 0, 0, f2b(1.0f)}},
        {158, 2, {0xFF, 0xFF, 0, 0, 0, 0, 0, 0},
         {f2b(1.0f), 0, 0, f2b(1.0f)}},
        {159, 2, {0x00, 0x80, 0, 0, 0, 0, 0, 0},
         {snorm_ref_bits(0x8000u, 16), 0, 0, f2b(1.0f)}},
        {159, 2, {0xFF, 0x7F, 0, 0, 0, 0, 0, 0},
         {f2b(1.0f), 0, 0, f2b(1.0f)}},
        {159, 2, {0x00, 0x40, 0, 0, 0, 0, 0, 0},
         {snorm_ref_bits(0x4000u, 16), 0, 0, f2b(1.0f)}},
        {159, 2, {0x00, 0xC0, 0, 0, 0, 0, 0, 0},
         {snorm_ref_bits(0xC000u, 16), 0, 0, f2b(1.0f)}},
        {160, 4, {0x34, 0x12, 0xCD, 0xAB, 0, 0, 0, 0},
         {unorm_ref_bits(0x1234u, 16), unorm_ref_bits(0xABCDu, 16), 0,
          f2b(1.0f)}},
        {161, 4, {0x00, 0x80, 0x00, 0x40, 0, 0, 0, 0},
         {snorm_ref_bits(0x8000u, 16), snorm_ref_bits(0x4000u, 16), 0,
          f2b(1.0f)}},
        {162, 8, {0x00, 0x00, 0x00, 0x80, 0xFF, 0xFF, 0x00, 0x40},
         {0, unorm_ref_bits(0x8000u, 16), f2b(1.0f),
          unorm_ref_bits(0x4000u, 16)}},
        {163, 8, {0x00, 0x80, 0xFF, 0x7F, 0x00, 0xC0, 0x00, 0x40},
         {snorm_ref_bits(0x8000u, 16), f2b(1.0f),
          snorm_ref_bits(0xC000u, 16), snorm_ref_bits(0x4000u, 16)}},
    };
    for (const SingleCase& sc : singles) {
      d.base = 0x34000;
      d.width = 2; d.height = 2; d.pitch = 2 * sc.bpp;
      d.format = sc.fmt; d.layerCount = 0; d.mipCount = 1;
      d.wrapU = 0; d.wrapV = 0; d.flags = 0;
      putBytes(d.base + sc.bpp, sc.bytes, sc.bpp);
      writeDesc(0x900, d);
      pulseInvalidate();
      u[0] = 1; v[0] = 0;
      Sample s1 = runTmu(true, 0x900, 0x1, u, v);
      bool ok1 = !s1.fault && s1.r[0] == sc.want[0] &&
                 s1.g[0] == sc.want[1] && s1.b[0] == sc.want[2] &&
                 s1.a[0] == sc.want[3];
      if (!ok1) {
        std::printf("FAIL generic single fmt %u: got (%08x %08x %08x %08x) "
                    "want (%08x %08x %08x %08x)\n", sc.fmt,
                    s1.r[0], s1.g[0], s1.b[0], s1.a[0],
                    sc.want[0], sc.want[1], sc.want[2], sc.want[3]);
      }
      char label[96];
      std::snprintf(label, sizeof(label),
                    "generic single-texel format %u decode exact", sc.fmt);
      check(ok1, label);
    }
  }

  // Bounded UNORM/SNORM MSAA sample-index fetch and block-texel fetches.
  {
    // 8x R16G16_UNORM: pitch = width * 4 * 8 = 64.
    Desc msu;
    msu.base = 0x36000; msu.width = 2; msu.height = 2; msu.pitch = 64;
    msu.format = 160; msu.mipCount = 1; msu.layerCount = 8;
    msu.wrapU = 0; msu.wrapV = 0; msu.flags = 0; msu.filter = 0;
    for (uint32_t sm = 0; sm < 8; sm++) {
      uint16_t rg[2] = {static_cast<uint16_t>(0x1000u + sm * 0x1111u),
                        static_cast<uint16_t>(0x8000u + sm * 0x0800u)};
      putBytes(msu.base + 1 * msu.pitch + (1 * 8 + sm) * 4,
               reinterpret_cast<const uint8_t *>(rg), 4);
    }
    writeDesc(0x900, msu);
    pulseInvalidate();
    uint32_t mu[32]{}, mv[32]{}, ml[32]{};
    for (int l = 0; l < 8; l++) { mu[l] = 1; mv[l] = 1; ml[l] = l; }
    Sample m8 = runTmu(true, 0x900, 0xff, mu, mv, 200000, false, nullptr,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       ml);
    bool m8ok = !m8.fault;
    for (int l = 0; l < 8 && m8ok; l++) {
      const uint16_t rg[2] = {
          static_cast<uint16_t>(0x1000u + l * 0x1111u),
          static_cast<uint16_t>(0x8000u + l * 0x0800u)};
      if (m8.r[l] != unorm_ref_bits(rg[0], 16) ||
          m8.g[l] != unorm_ref_bits(rg[1], 16) || m8.b[l] != 0 ||
          m8.a[l] != f2b(1.0f))
        m8ok = false;
    }
    check(m8ok, "generic R16G16_UNORM 8x MSAA TLD sample fetch exact");

    // 4x R16G16B16A16_SNORM: pitch = width * 8 * 4 = 64.
    Desc mss;
    mss.base = 0x37000; mss.width = 2; mss.height = 2; mss.pitch = 64;
    mss.format = 163; mss.mipCount = 1; mss.layerCount = 4;
    mss.wrapU = 0; mss.wrapV = 0; mss.flags = 0; mss.filter = 0;
    for (uint32_t sm = 0; sm < 4; sm++) {
      int16_t v[4] = {static_cast<int16_t>(-32768 + sm * 1000),
                      static_cast<int16_t>(32767 - sm * 2000),
                      static_cast<int16_t>(-16384 + sm * 3000),
                      static_cast<int16_t>(16384 - sm * 4000)};
      putBytes(mss.base + 0 * mss.pitch + (1 * 4 + sm) * 8,
               reinterpret_cast<const uint8_t *>(v), 8);
    }
    writeDesc(0x900, mss);
    pulseInvalidate();
    for (int l = 0; l < 4; l++) { mu[l] = 1; mv[l] = 0; ml[l] = l; }
    Sample msn = runTmu(true, 0x900, 0xf, mu, mv, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        ml);
    bool msnok = !msn.fault;
    for (int l = 0; l < 4 && msnok; l++) {
      const int16_t v[4] = {static_cast<int16_t>(-32768 + l * 1000),
                            static_cast<int16_t>(32767 - l * 2000),
                            static_cast<int16_t>(-16384 + l * 3000),
                            static_cast<int16_t>(16384 - l * 4000)};
      if (msn.r[l] != snorm_ref_bits(static_cast<uint16_t>(v[0]), 16) ||
          msn.g[l] != snorm_ref_bits(static_cast<uint16_t>(v[1]), 16) ||
          msn.b[l] != snorm_ref_bits(static_cast<uint16_t>(v[2]), 16) ||
          msn.a[l] != snorm_ref_bits(static_cast<uint16_t>(v[3]), 16))
        msnok = false;
    }
    check(msnok, "generic R16G16B16A16_SNORM 4x MSAA TLD sample fetch exact");

    // Raw block-texel view TEX nearest on 8-byte SNORM blocks (2x2 grid).
    Desc bsn;
    bsn.base = 0x38000; bsn.width = 2; bsn.height = 2; bsn.pitch = 16;
    bsn.format = 163; bsn.mipCount = 1; bsn.layerCount = 0;
    bsn.wrapU = 0; bsn.wrapV = 0; bsn.flags = 0; bsn.filter = 0;
    for (uint32_t t = 0; t < 4; t++) {
      int16_t v[4] = {static_cast<int16_t>(-32768 + t * 10000),
                      static_cast<int16_t>(32767 - t * 5000),
                      static_cast<int16_t>(-1000 * (t + 1)),
                      static_cast<int16_t>(1000 * (t + 1))};
      putBytes(bsn.base + (t / 2) * bsn.pitch + (t % 2) * 8,
               reinterpret_cast<const uint8_t *>(v), 8);
    }
    writeDesc(0x900, bsn);
    pulseInvalidate();
    float buv[4][2] = {{0.25f, 0.25f}, {0.75f, 0.25f},
                       {0.25f, 0.75f}, {0.75f, 0.75f}};
    for (int l = 0; l < 4; l++) {
      u[l] = 0; v[l] = 0;
      std::memcpy(&u[l], &buv[l][0], 4);
      std::memcpy(&v[l], &buv[l][1], 4);
    }
    Sample bsnr = runTmu(false, 0x900, 0xf, u, v);
    bool bsnok = !bsnr.fault;
    for (int l = 0; l < 4 && bsnok; l++) {
      const int16_t v[4] = {static_cast<int16_t>(-32768 + l * 10000),
                           static_cast<int16_t>(32767 - l * 5000),
                           static_cast<int16_t>(-1000 * (l + 1)),
                           static_cast<int16_t>(1000 * (l + 1))};
      if (bsnr.r[l] != snorm_ref_bits(static_cast<uint16_t>(v[0]), 16) ||
          bsnr.g[l] != snorm_ref_bits(static_cast<uint16_t>(v[1]), 16) ||
          bsnr.b[l] != snorm_ref_bits(static_cast<uint16_t>(v[2]), 16) ||
          bsnr.a[l] != snorm_ref_bits(static_cast<uint16_t>(v[3]), 16))
        bsnok = false;
    }
    check(bsnok, "generic R16G16B16A16_SNORM block-texel TEX nearest exact");

    // SNORM border uses float 0/1 values (not raw integer 0/1) and the
    // component swizzle maps decoded SNORM channels.
    Desc bsw;
    bsw.base = 0x34000; bsw.width = 2; bsw.height = 2; bsw.pitch = 2;
    bsw.format = 154; bsw.mipCount = 1; bsw.layerCount = 0;
    bsw.wrapU = 3; bsw.wrapV = 3; bsw.flags = 2u << 2; bsw.filter = 0;
    writeDesc(0x900, bsw);
    pulseInvalidate();
    float ou = -0.25f, ov = 0.5f;
    u[0] = 0; v[0] = 0;
    std::memcpy(&u[0], &ou, 4);
    std::memcpy(&v[0], &ov, 4);
    Sample bwhite = runTmu(false, 0x900, 0x1, u, v);
    check(!bwhite.fault && bwhite.r[0] == f2b(1.0f) &&
              bwhite.g[0] == f2b(1.0f) && bwhite.b[0] == f2b(1.0f) &&
              bwhite.a[0] == f2b(1.0f),
          "generic SNORM border white returns float 1.0");
    bsw.flags = 0;
    writeDesc(0x900, bsw);
    pulseInvalidate();
    Sample bblack = runTmu(false, 0x900, 0x1, u, v);
    check(!bblack.fault && bblack.r[0] == 0 && bblack.g[0] == 0 &&
              bblack.b[0] == 0 && bblack.a[0] == 0,
          "generic SNORM border transparent black returns zero");
    Desc swz;
    swz.base = 0x35000; swz.width = 2; swz.height = 2; swz.pitch = 4;
    swz.format = 156; swz.mipCount = 1; swz.layerCount = 0;
    swz.wrapU = 0; swz.wrapV = 0; swz.flags = 0; swz.filter = 0;
    uint8_t srg[2] = {0x40, 0xC0};  // 64/127, -64/127
    putBytes(swz.base + 0 * swz.pitch + 1 * 2, srg, 2);
    // Output (0, 1, src.R, src.G) = swizzle codes 1,2,3,4.
    swz.swizzle = 1u | (2u << 3) | (3u << 6) | (4u << 9);
    writeDesc(0x900, swz);
    pulseInvalidate();
    u[0] = 1; v[0] = 0;
    Sample swr = runTmu(true, 0x900, 0x1, u, v);
    check(!swr.fault && swr.r[0] == 0 && swr.g[0] == f2b(1.0f) &&
              swr.b[0] == snorm_ref_bits(0x40u, 8) &&
              swr.a[0] == snorm_ref_bits(0xC0u, 8),
          "generic SNORM component swizzle exact");

    // Unsupported generic forms on the new SNORM ID stay loud (code 1).
    Desc nb = swz;
    nb.swizzle = 0; nb.wrapU = 0; nb.wrapV = 0; nb.flags = 0;
    struct GenNeg { Desc d; const char *what; };
    Desc nlin = nb; nlin.filter = 1;
    Desc naniso = nb; naniso.flags = 1u << 4;
    Desc ntri = nb; ntri.flags = 1u;
    Desc narray = nb; narray.flags = 1u << 7; narray.layerCount = 0;
    Desc narraybig = nb; narraybig.flags = 1u << 7;
    narraybig.layerCount = 257;
    Desc ncube = nb; ncube.flags = 1u << 27; ncube.layerCount = 5;
    Desc ncube12 = nb; ncube12.flags = 1u << 27; ncube12.layerCount = 12;
    Desc nvol = nb; nvol.flags = 1u << 28; nvol.layerCount = 2;
    Desc nminmax = nb; nminmax.flags = 1u << 16;
    Desc ncmp = nb; ncmp.flags = 1u << 6;
    Desc nns = nb; nns.flags = 1u << 29;
    GenNeg ngs[] = {
        {nlin, "generic SNORM linear filter faults code 1"},
        {naniso, "generic SNORM anisotropy faults code 1"},
        {ntri, "generic SNORM trilinear flag faults code 1"},
        {narray, "generic SNORM array layer count 0 faults code 1"},
        {narraybig, "generic SNORM array layer count 257 faults code 1"},
        {ncube, "generic SNORM cube layer count 5 faults code 1"},
        {ncube12, "generic SNORM single-cube layer count 12 faults code 1"},
        {nvol, "generic SNORM volume faults code 1"},
        {nminmax, "generic SNORM min/max reduction faults code 1"},
        {ncmp, "generic SNORM compare flag faults code 1"},
        {nns, "generic SNORM non-seamless flag without cube faults code 1"},
    };
    for (const GenNeg &ng : ngs) {
      writeDesc(0x900, ng.d);
      pulseInvalidate();
      Sample r = runTmu(false, 0x900, 0x1, u, v);
      check(r.fault && r.code == 1, ng.what);
    }
  }

  // MSAA generic negatives: TEX only, bad sample index, bad pitch/format.
  d.base = 0x20000; d.width = 2; d.height = 2; d.pitch = 64;
  d.layerCount = 4; d.format = 144; d.wrapU = 0; d.wrapV = 0; d.flags = 0;
  writeDesc(0x900, d);
  pulseInvalidate();
  for (int l = 0; l < 4; l++) { u[l] = 0; v[l] = 0; lyr[l] = 0; }
  Sample mt = runTmu(false, 0x900, 0x1, u, v);
  check(mt.fault && mt.code == 1, "generic MSAA TEX faults code 1");
  int bad_s = -1;
  lyr[0] = static_cast<uint32_t>(bad_s);
  Sample mbad = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       lyr);
  check(mbad.fault && mbad.code == 3,
        "generic MSAA negative sample index faults code 3");
  lyr[0] = 4;
  Sample mbad2 = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        lyr);
  check(mbad2.fault && mbad2.code == 3,
        "generic MSAA sample index 4 of 4 faults code 3");
  d.pitch = 32;
  writeDesc(0x900, d);
  pulseInvalidate();
  lyr[0] = 0;
  Sample mpitch = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         lyr);
  check(mpitch.fault && mpitch.code == 1,
        "generic MSAA bad rowPitch faults code 1");

  // ------------------------------------------------------------------
  // Packed unsigned-float generic IDs 164 (B10G11R11/UFLOAT_PACK32) and
  // 165 (E5B9G9R9/UFLOAT_PACK32): exact edge/subnormal/inf/NaN decode,
  // 2D TEX/TLD, MSAA sample-index TLD, raw/block-texel-style views,
  // border/swizzle and loud invalid-descriptor rejects.
  // ------------------------------------------------------------------
  {
    auto pack_b10 = [](uint32_t r, uint32_t g, uint32_t b) -> uint32_t {
      return (b << 22) | (g << 11) | r;
    };
    auto u11 = [](uint32_t e, uint32_t m) -> uint32_t {
      return (e << 6) | m;
    };
    auto u10 = [](uint32_t e, uint32_t m) -> uint32_t {
      return (e << 5) | m;
    };
    auto pack_e5 = [](uint32_t e, uint32_t r, uint32_t g,
                      uint32_t b) -> uint32_t {
      return (e << 27) | (b << 18) | (g << 9) | r;
    };
    const uint32_t words164[8] = {
        pack_b10(0, 0, 0),
        pack_b10(u11(0, 1), u11(0, 63), u10(0, 1)),
        pack_b10(u11(1, 0), u11(30, 63), u10(30, 31)),
        pack_b10(u11(31, 0), u11(31, 0), u10(31, 0)),
        pack_b10(u11(31, 1), u11(31, 63), u10(31, 1)),
        pack_b10(u11(15, 0), u11(15, 32), u10(15, 0)),
        pack_b10(u11(14, 0), u11(16, 0), u10(14, 0)),
        pack_b10(u11(0, 63), u11(1, 0), u10(0, 31)),
    };
    const uint32_t words165[8] = {
        pack_e5(0, 0, 0, 0),
        pack_e5(0, 1, 511, 1),
        pack_e5(1, 511, 1, 256),
        pack_e5(15, 0, 511, 1),
        pack_e5(16, 256, 128, 511),
        pack_e5(24, 511, 255, 1),
        pack_e5(31, 511, 511, 511),
        pack_e5(31, 1, 0, 511),
    };
    struct PackedUf {
      uint32_t fmt;
      const uint32_t *words;
      const char *name;
    };
    const PackedUf pufs[2] = {
        {164, words164, "B10G11R11"},
        {165, words165, "E5B9G9R9"},
    };
    for (const PackedUf &pf : pufs) {
      auto decode = [&](uint32_t word, uint32_t out[4]) {
        if (pf.fmt == 164) decode_b10g11r11_ref(word, out);
        else decode_e5b9g9r9_ref(word, out);
      };
      char label[128];

      // 4x4 raw 4-byte texel grid with padded rowPitch=24 (aligned to the
      // 4-byte texel).  Eight edge words repeat across the grid.
      Desc pd;
      pd.base = 0x50000;
      pd.width = 4; pd.height = 4; pd.pitch = 24;
      pd.format = pf.fmt; pd.mipCount = 1; pd.layerCount = 0;
      pd.wrapU = 0; pd.wrapV = 0; pd.flags = 0; pd.filter = 0;
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++)
          put32(pd.base + y * pd.pitch + x * 4,
                pf.words[(y * 4 + x) & 7]);
      writeDesc(0x900, pd);
      pulseInvalidate();

      // 2D nearest TEX at the 16 texel centers.
      uint32_t gu[32]{}, gv[32]{};
      for (uint32_t i = 0; i < 16; i++) {
        const float fu = (static_cast<float>(i & 3u) + 0.5f) / 4.0f;
        const float fv = (static_cast<float>(i >> 2) + 0.5f) / 4.0f;
        std::memcpy(&gu[i], &fu, 4);
        std::memcpy(&gv[i], &fv, 4);
      }
      Sample gtex = runTmu(false, 0x900, 0xffffu, gu, gv);
      bool gtok = !gtex.fault;
      for (uint32_t i = 0; i < 16 && gtok; i++) {
        uint32_t want[4];
        decode(pf.words[i & 7], want);
        if (gtex.r[i] != want[0] || gtex.g[i] != want[1] ||
            gtex.b[i] != want[2] || gtex.a[i] != want[3])
          gtok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s 2D TEX nearest exact decode", pf.fmt,
                    pf.name);
      check(gtok, label);

      // 2D TLD fetch over all 16 texels.
      for (uint32_t i = 0; i < 16; i++) {
        gu[i] = i & 3u;
        gv[i] = i >> 2;
      }
      Sample gtld = runTmu(true, 0x900, 0xffffu, gu, gv);
      bool gtldok = !gtld.fault;
      for (uint32_t i = 0; i < 16 && gtldok; i++) {
        uint32_t want[4];
        decode(pf.words[i & 7], want);
        if (gtld.r[i] != want[0] || gtld.g[i] != want[1] ||
            gtld.b[i] != want[2] || gtld.a[i] != want[3])
          gtldok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s 2D TLD fetch exact decode", pf.fmt,
                    pf.name);
      check(gtldok, label);

      // CLAMP_TO_BORDER white/opaque-black/transparent on float border.
      Desc pb = pd;
      pb.width = 2; pb.height = 2; pb.pitch = 8;
      pb.wrapU = 3; pb.wrapV = 3;
      float bou = -0.25f, bov = 0.5f;
      uint32_t bu[32]{}, bv[32]{};
      std::memcpy(&bu[0], &bou, 4);
      std::memcpy(&bv[0], &bov, 4);
      pb.flags = 2u << 2;  // opaque white
      writeDesc(0x900, pb);
      pulseInvalidate();
      Sample bwhite = runTmu(false, 0x900, 0x1, bu, bv);
      check(!bwhite.fault && bwhite.r[0] == f2b(1.0f) &&
                bwhite.g[0] == f2b(1.0f) && bwhite.b[0] == f2b(1.0f) &&
                bwhite.a[0] == f2b(1.0f),
            "generic packed UFLOAT border white returns 1.0 channels");
      pb.flags = 1u << 2;  // opaque black: RGB 0, A 1
      writeDesc(0x900, pb);
      pulseInvalidate();
      Sample bblack = runTmu(false, 0x900, 0x1, bu, bv);
      check(!bblack.fault && bblack.r[0] == 0 && bblack.g[0] == 0 &&
                bblack.b[0] == 0 && bblack.a[0] == f2b(1.0f),
            "generic packed UFLOAT opaque border returns A=1");
      pb.flags = 0;  // transparent black
      writeDesc(0x900, pb);
      pulseInvalidate();
      Sample bclear = runTmu(false, 0x900, 0x1, bu, bv);
      check(!bclear.fault && bclear.r[0] == 0 && bclear.g[0] == 0 &&
                bclear.b[0] == 0 && bclear.a[0] == 0,
            "generic packed UFLOAT transparent border returns zero");

      // Component swizzle on a decoded texel: (0, 1, src.R, src.G).
      Desc sw = pd;
      sw.swizzle = 1u | (2u << 3) | (3u << 6) | (4u << 9);
      writeDesc(0x900, sw);
      pulseInvalidate();
      uint32_t su[32]{}, sv[32]{};
      su[0] = 1; sv[0] = 0;
      Sample swr = runTmu(true, 0x900, 0x1, su, sv);
      uint32_t swant[4];
      decode(pf.words[1], swant);
      check(!swr.fault && swr.r[0] == 0 && swr.g[0] == f2b(1.0f) &&
                swr.b[0] == swant[0] && swr.a[0] == swant[1],
            "generic packed UFLOAT component swizzle exact");

      // 4x MSAA TLD: interleaved sample layout, sample index in ra+7.
      Desc pm;
      pm.base = 0x52000;
      pm.width = 2; pm.height = 2; pm.pitch = 32;
      pm.format = pf.fmt; pm.mipCount = 1; pm.layerCount = 4;
      pm.wrapU = 0; pm.wrapV = 0; pm.flags = 0; pm.filter = 0;
      for (uint32_t y = 0; y < 2; y++)
        for (uint32_t x = 0; x < 2; x++)
          for (uint32_t sm = 0; sm < 4; sm++)
            put32(pm.base + y * pm.pitch + (x * 4 + sm) * 4,
                  pf.words[(x + y * 2 + sm) & 7]);
      writeDesc(0x900, pm);
      pulseInvalidate();
      uint32_t mu[32]{}, mv[32]{}, ml[32]{};
      for (uint32_t sm = 0; sm < 4; sm++) {
        mu[sm] = 1; mv[sm] = 1; ml[sm] = sm;
      }
      Sample ms = runTmu(true, 0x900, 0xf, mu, mv, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         ml);
      bool msok = !ms.fault;
      for (uint32_t sm = 0; sm < 4 && msok; sm++) {
        uint32_t want[4];
        decode(pf.words[(1 + 1 * 2 + sm) & 7], want);
        if (ms.r[sm] != want[0] || ms.g[sm] != want[1] ||
            ms.b[sm] != want[2] || ms.a[sm] != want[3])
          msok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s 4x MSAA TLD sample fetch exact", pf.fmt,
                    pf.name);
      check(msok, label);

      // Out-of-range MSAA sample index and TEX on MSAA are loud faults.
      uint32_t badLayer[32]{};
      badLayer[0] = 4;
      uint32_t oneU[32]{}, oneV[32]{};
      Sample msbad = runTmu(true, 0x900, 0x1, oneU, oneV, 200000, false,
                            nullptr, nullptr, false, nullptr, nullptr,
                            nullptr, nullptr, badLayer);
      check(msbad.fault && msbad.code == 3,
            "generic packed UFLOAT MSAA out-of-range sample faults code 3");
      Sample mstex = runTmu(false, 0x900, 0x1, oneU, oneV);
      check(mstex.fault && mstex.code == 1,
            "generic packed UFLOAT MSAA TEX faults code 1");

      // Uncompressed raw/block-texel-style 2x2 grid with pitch 16
      // (8-byte rows padded to 16): nearest TEX/TLD exact.
      Desc pv;
      pv.base = 0x54000;
      pv.width = 2; pv.height = 2; pv.pitch = 16;
      pv.format = pf.fmt; pv.mipCount = 1; pv.layerCount = 0;
      pv.wrapU = 0; pv.wrapV = 0; pv.flags = 0; pv.filter = 0;
      for (uint32_t t = 0; t < 4; t++)
        put32(pv.base + (t >> 1) * pv.pitch + (t & 1) * 4,
              pf.words[t]);
      writeDesc(0x900, pv);
      pulseInvalidate();
      uint32_t vu[32]{}, vv[32]{};
      const float c2[4][2] = {{0.25f, 0.25f}, {0.75f, 0.25f},
                              {0.25f, 0.75f}, {0.75f, 0.75f}};
      for (uint32_t t = 0; t < 4; t++) {
        std::memcpy(&vu[t], &c2[t][0], 4);
        std::memcpy(&vv[t], &c2[t][1], 4);
      }
      Sample pvt = runTmu(false, 0x900, 0xf, vu, vv);
      bool pvok = !pvt.fault;
      for (uint32_t t = 0; t < 4 && pvok; t++) {
        uint32_t want[4];
        decode(pf.words[t], want);
        if (pvt.r[t] != want[0] || pvt.g[t] != want[1] ||
            pvt.b[t] != want[2] || pvt.a[t] != want[3])
          pvok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s raw block-texel-view TEX exact", pf.fmt,
                    pf.name);
      check(pvok, label);
      for (uint32_t t = 0; t < 4; t++) {
        vu[t] = t & 1u;
        vv[t] = t >> 1;
      }
      Sample pvf = runTmu(true, 0x900, 0xf, vu, vv);
      bool pvfok = !pvf.fault;
      for (uint32_t t = 0; t < 4 && pvfok; t++) {
        uint32_t want[4];
        decode(pf.words[t], want);
        if (pvf.r[t] != want[0] || pvf.g[t] != want[1] ||
            pvf.b[t] != want[2] || pvf.a[t] != want[3])
          pvfok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s raw block-texel-view TLD exact", pf.fmt,
                    pf.name);
      check(pvfok, label);

      // Loud invalid generic descriptors for IDs 164/165 (all code 1).
      Desc nb = pd;
      nb.base = 0x50000;
      nb.width = 2; nb.height = 2; nb.pitch = 8;
      nb.mipCount = 1; nb.layerCount = 0;
      nb.wrapU = 0; nb.wrapV = 0; nb.flags = 0; nb.filter = 0;
      nb.swizzle = 0;
      struct BadPacked {
        Desc d;
        bool tld;
        const char *what;
      };
      Desc nlin = nb; nlin.filter = 1;
      Desc nmip = nb; nmip.mipCount = 2;
      Desc narr = nb; narr.flags = 1u << 7; narr.layerCount = 0;
      Desc narrbig = nb; narrbig.flags = 1u << 7;
      narrbig.layerCount = 257;
      Desc ncube = nb; ncube.flags = 1u << 27; ncube.layerCount = 5;
      Desc ncube12 = nb; ncube12.flags = 1u << 27; ncube12.layerCount = 12;
      Desc nvol = nb; nvol.flags = 1u << 28; nvol.layerCount = 2;
      Desc ntri = nb; ntri.flags = 1u;
      Desc naniso = nb; naniso.flags = 1u << 4;
      Desc nred = nb; nred.flags = 1u << 16;
      Desc ncmp = nb; ncmp.flags = 1u << 6;
      Desc npitch = nb; npitch.pitch = 10;
      Desc nsmall = nb; nsmall.pitch = 4;
      Desc nbase = nb; nbase.base = 0x50002;
      Desc nmsbad = nb; nmsbad.layerCount = 4; nmsbad.pitch = 8;
      BadPacked bads[] = {
          {nlin, false, "linear filter"},
          {nmip, false, "multi-mip"},
          {narr, false, "array layer count 0"},
          {narrbig, false, "array layer count 257"},
          {ncube, false, "cube layer count 5"},
          {ncube12, false, "single cube layer count 12"},
          {nvol, false, "volume flag"},
          {ntri, false, "trilinear flag"},
          {naniso, false, "anisotropy"},
          {nred, false, "min/max reduction"},
          {ncmp, false, "compare flag"},
          {npitch, false, "unaligned rowPitch"},
          {nsmall, false, "short rowPitch"},
          {nbase, false, "unaligned base"},
          {nmsbad, true, "bad MSAA rowPitch"},
      };
      uint32_t zu[32]{}, zv[32]{};
      for (const BadPacked &bp : bads) {
        writeDesc(0x900, bp.d);
        pulseInvalidate();
        Sample r = runTmu(bp.tld, 0x900, 0x1, zu, zv);
        std::snprintf(label, sizeof(label),
                      "generic %u %s %s faults code 1", pf.fmt, pf.name,
                      bp.what);
        check(r.fault && r.code == 1, label);
      }
    }
  }

  // ------------------------------------------------------------------
  // Additive generic ID 166: R10X6G10X6B10X6A10X6_UNORM_4PACK16
  // (four 10-bit UNORM components in bits 6/22/38/54 of each 8-byte
  // texel, low 6 bits padding).  2D nearest TEX/TLD, 4x/8x MSAA TLD,
  // border/swizzle and loud invalid-descriptor rejects.
  // ------------------------------------------------------------------
  {
    auto pack10 = [](uint32_t r, uint32_t g, uint32_t b, uint32_t a,
                     uint32_t pad) -> uint64_t {
      const uint32_t c[4] = {r, g, b, a};
      uint64_t w = 0;
      for (uint32_t i = 0; i < 4; ++i)
        w |= static_cast<uint64_t>(((c[i] & 0x3FFu) << 6) |
                                   (pad & 0x3Fu))
             << (16u * i);
      return w;
    };
    auto put10 = [&](uint64_t addr, uint64_t w) {
      putBytes(addr, reinterpret_cast<const uint8_t *>(&w), 8);
    };
    auto decode10 = [&](uint64_t w, uint32_t out[4]) {
      for (uint32_t c = 0; c < 4; ++c)
        out[c] = unorm_ref_bits(
            static_cast<uint32_t>((w >> (16u * c + 6u)) & 0x3FFu), 10);
    };
    const uint32_t raws[8] = {0, 1, 2, 255, 511, 512, 1022, 1023};
    uint64_t pat[16];
    for (uint32_t i = 0; i < 16; ++i)
      pat[i] = pack10(raws[i & 7u], raws[(i * 3u + 1u) & 7u],
                      raws[(i * 5u + 2u) & 7u],
                      raws[(i * 7u + 3u) & 7u], (i * 13u + 5u) & 0x3Fu);

    Desc fd;
    fd.base = 0x58000;
    fd.width = 4;
    fd.height = 4;
    fd.pitch = 40;  // width * 8 + 8 padding, 8-byte aligned
    fd.format = 166;
    fd.mipCount = 1;
    fd.layerCount = 0;
    fd.wrapU = 0;
    fd.wrapV = 0;
    fd.flags = 0;
    fd.filter = 0;
    fd.swizzle = 0;
    for (uint32_t y = 0; y < 4; ++y)
      for (uint32_t x = 0; x < 4; ++x)
        put10(fd.base + y * fd.pitch + x * 8, pat[y * 4 + x]);
    writeDesc(0x900, fd);
    pulseInvalidate();

    uint32_t gu[32]{}, gv[32]{};
    for (uint32_t i = 0; i < 16; ++i) {
      const float fu = (static_cast<float>(i & 3u) + 0.5f) / 4.0f;
      const float fv = (static_cast<float>(i >> 2) + 0.5f) / 4.0f;
      std::memcpy(&gu[i], &fu, 4);
      std::memcpy(&gv[i], &fv, 4);
    }
    Sample tex = runTmu(false, 0x900, 0xffffu, gu, gv);
    bool texok = !tex.fault;
    for (uint32_t i = 0; i < 16 && texok; ++i) {
      uint32_t want[4];
      decode10(pat[i], want);
      if (tex.r[i] != want[0] || tex.g[i] != want[1] ||
          tex.b[i] != want[2] || tex.a[i] != want[3])
        texok = false;
    }
    check(texok, "generic ID 166 RGBA10X6 2D TEX nearest exact decode");

    for (uint32_t i = 0; i < 16; ++i) {
      gu[i] = i & 3u;
      gv[i] = i >> 2;
    }
    Sample tld = runTmu(true, 0x900, 0xffffu, gu, gv);
    bool tldok = !tld.fault;
    for (uint32_t i = 0; i < 16 && tldok; ++i) {
      uint32_t want[4];
      decode10(pat[i], want);
      if (tld.r[i] != want[0] || tld.g[i] != want[1] ||
          tld.b[i] != want[2] || tld.a[i] != want[3])
        tldok = false;
    }
    check(tldok, "generic ID 166 RGBA10X6 2D TLD fetch exact decode");

    // CLAMP_TO_BORDER white/opaque/transparent and component swizzle.
    Desc fb = fd;
    fb.width = 2;
    fb.height = 2;
    fb.pitch = 16;
    fb.wrapU = 3;
    fb.wrapV = 3;
    fb.flags = 2u << 2;  // opaque white
    writeDesc(0x900, fb);
    pulseInvalidate();
    float bou = -0.25f, bov = 0.5f;
    uint32_t bu[32]{}, bv[32]{};
    std::memcpy(&bu[0], &bou, 4);
    std::memcpy(&bv[0], &bov, 4);
    Sample bwhite = runTmu(false, 0x900, 0x1, bu, bv);
    check(!bwhite.fault && bwhite.r[0] == f2b(1.0f) &&
              bwhite.g[0] == f2b(1.0f) && bwhite.b[0] == f2b(1.0f) &&
              bwhite.a[0] == f2b(1.0f),
          "generic ID 166 RGBA10X6 border white returns 1.0 channels");
    fb.flags = 0;
    writeDesc(0x900, fb);
    pulseInvalidate();
    Sample bclear = runTmu(false, 0x900, 0x1, bu, bv);
    check(!bclear.fault && bclear.r[0] == 0 && bclear.g[0] == 0 &&
              bclear.b[0] == 0 && bclear.a[0] == 0,
          "generic ID 166 RGBA10X6 transparent border returns zero");
    Desc sw = fd;
    sw.swizzle = 1u | (2u << 3) | (3u << 6) | (4u << 9);
    writeDesc(0x900, sw);
    pulseInvalidate();
    gu[0] = 1;
    gv[0] = 0;
    Sample swr = runTmu(true, 0x900, 0x1, gu, gv);
    uint32_t swant[4];
    decode10(pat[1], swant);
    check(!swr.fault && swr.r[0] == 0 && swr.g[0] == f2b(1.0f) &&
              swr.b[0] == swant[0] && swr.a[0] == swant[1],
          "generic ID 166 RGBA10X6 component swizzle exact");

    // 4x and 8x MSAA TLD sample fetch.
    for (uint32_t samples : {4u, 8u}) {
      Desc md;
      md.base = 0x5a000;
      md.width = 2;
      md.height = 2;
      md.pitch = 2 * 8 * samples;
      md.format = 166;
      md.mipCount = 1;
      md.layerCount = samples;
      md.wrapU = 0;
      md.wrapV = 0;
      md.flags = 0;
      md.filter = 0;
      md.swizzle = 0;
      uint64_t mpat[2][2][8];
      for (uint32_t y = 0; y < 2; ++y)
        for (uint32_t x = 0; x < 2; ++x)
          for (uint32_t sm = 0; sm < samples; ++sm) {
            const uint32_t b = (x * 3u + y * 5u + sm * 7u) & 7u;
            mpat[y][x][sm] =
                pack10(raws[b], raws[(b + 1) & 7u], raws[(b + 2) & 7u],
                       raws[(b + 3) & 7u],
                       (sm * 9u + x * 3u + y + 1u) & 0x3Fu);
            put10(md.base + y * md.pitch + (x * samples + sm) * 8,
                  mpat[y][x][sm]);
          }
      writeDesc(0x900, md);
      pulseInvalidate();
      uint32_t mu[32]{}, mv[32]{}, ml[32]{};
      for (uint32_t sm = 0; sm < samples; ++sm) {
        mu[sm] = 1;
        mv[sm] = 1;
        ml[sm] = sm;
      }
      Sample ms = runTmu(true, 0x900, samples == 4 ? 0xfu : 0xffu, mu, mv,
                         200000, false, nullptr, nullptr, false, nullptr,
                         nullptr, nullptr, nullptr, ml);
      bool msok = !ms.fault;
      for (uint32_t sm = 0; sm < samples && msok; ++sm) {
        uint32_t want[4];
        decode10(mpat[1][1][sm], want);
        if (ms.r[sm] != want[0] || ms.g[sm] != want[1] ||
            ms.b[sm] != want[2] || ms.a[sm] != want[3])
          msok = false;
      }
      char label[96];
      std::snprintf(label, sizeof(label),
                    "generic ID 166 RGBA10X6 %ux MSAA TLD exact", samples);
      check(msok, label);
    }

    // Loud invalid generic descriptors for ID 166 (all code 1).
    Desc nb = fd;
    nb.width = 2;
    nb.height = 2;
    nb.pitch = 16;
    nb.mipCount = 1;
    nb.layerCount = 0;
    nb.wrapU = 0;
    nb.wrapV = 0;
    nb.flags = 0;
    nb.filter = 0;
    nb.swizzle = 0;
    struct Bad10 { Desc d; bool tld; const char *what; };
    Desc nlin = nb; nlin.filter = 1;
    Desc nmip = nb; nmip.mipCount = 2;
    Desc narr = nb; narr.flags = 1u << 7; narr.layerCount = 0;
    Desc narrbig = nb; narrbig.flags = 1u << 7;
    narrbig.layerCount = 257;
    Desc ncube = nb; ncube.flags = 1u << 27; ncube.layerCount = 5;
    Desc ncube12 = nb; ncube12.flags = 1u << 27; ncube12.layerCount = 12;
    Desc nvol = nb; nvol.flags = 1u << 28; nvol.layerCount = 2;
    Desc ntri = nb; ntri.flags = 1u;
    Desc naniso = nb; naniso.flags = 1u << 4;
    Desc nred = nb; nred.flags = 1u << 16;
    Desc ncmp = nb; ncmp.flags = 1u << 6;
    Desc npitch = nb; npitch.pitch = 12;
    Desc nsmall = nb; nsmall.pitch = 8;
    Desc nbase = nb; nbase.base = 0x58004;
    Desc nmsbad = nb; nmsbad.layerCount = 4; nmsbad.pitch = 16;
    Bad10 bads[] = {
        {nlin, false, "linear filter"},
        {nmip, false, "multi-mip"},
        {narr, false, "array layer count 0"},
        {narrbig, false, "array layer count 257"},
        {ncube, false, "cube layer count 5"},
        {ncube12, false, "single cube layer count 12"},
        {nvol, false, "volume flag"},
        {ntri, false, "trilinear flag"},
        {naniso, false, "anisotropy"},
        {nred, false, "min/max reduction"},
        {ncmp, false, "compare flag"},
        {npitch, false, "unaligned rowPitch"},
        {nsmall, false, "short rowPitch"},
        {nbase, false, "unaligned base"},
        {nmsbad, true, "bad MSAA rowPitch"},
    };
    uint32_t zu[32]{}, zv[32]{};
    for (const Bad10 &bp : bads) {
      writeDesc(0x900, bp.d);
      pulseInvalidate();
      Sample r = runTmu(bp.tld, 0x900, 0x1, zu, zv);
      char label[128];
      std::snprintf(label, sizeof(label),
                    "generic ID 166 RGBA10X6 %s faults code 1", bp.what);
      check(r.fault && r.code == 1, label);
    }
  }

  // ------------------------------------------------------------------
  // Additive generic IDs 128..166 on 2D-array and cube/cube-array
  // descriptors: nearest single-mip TEX/TLD exact decode for representative
  // UNORM, SNORM, UINT, SINT, SFLOAT, packed UFLOAT and RGBA10X6 formats,
  // layer-major indexing, address modes and loud descriptor/index faults.
  // ------------------------------------------------------------------
  {
    struct GenSpec { uint32_t fmt, bpp; const char *name; };
    const GenSpec specs[] = {
        {155, 2, "R8G8_UNORM"}, {156, 2, "R8G8_SNORM"},
        {132, 2, "R8G8_UINT"},  {133, 2, "R8G8_SINT"},
        {153, 16, "RGBA32F"},   {164, 4, "B10G11R11"},
        {165, 4, "E5B9G9R9"},   {166, 8, "RGBA10X6"},
    };
    auto fillRaw = [](uint32_t fmt, uint32_t layer, uint32_t x, uint32_t y,
                      uint8_t *raw, uint32_t bpp) {
      for (uint32_t i = 0; i < bpp; ++i)
        raw[i] = static_cast<uint8_t>((fmt * 37u + layer * 71u + y * 19u +
                                       x * 7u + i * 23u + 5u) & 0xffu);
    };
    auto decodeGen = [](uint32_t fmt, const uint8_t *raw, uint32_t out[4]) {
      out[0] = out[1] = out[2] = out[3] = 0;
      switch (fmt) {
        case 155:
          out[0] = unorm_ref_bits(raw[0], 8);
          out[1] = unorm_ref_bits(raw[1], 8);
          out[2] = 0;
          out[3] = f2b(1.0f);
          break;
        case 156:
          out[0] = snorm_ref_bits(raw[0], 8);
          out[1] = snorm_ref_bits(raw[1], 8);
          out[2] = 0;
          out[3] = f2b(1.0f);
          break;
        case 132:
          out[0] = raw[0];
          out[1] = raw[1];
          out[2] = 0;
          out[3] = 1u;
          break;
        case 133:
          out[0] = static_cast<uint32_t>(
              static_cast<int32_t>(static_cast<int8_t>(raw[0])));
          out[1] = static_cast<uint32_t>(
              static_cast<int32_t>(static_cast<int8_t>(raw[1])));
          out[2] = 0;
          out[3] = 1u;
          break;
        case 153:
          std::memcpy(out, raw, 16);
          break;
        case 164: {
          uint32_t w = 0;
          std::memcpy(&w, raw, 4);
          decode_b10g11r11_ref(w, out);
          break;
        }
        case 165: {
          uint32_t w = 0;
          std::memcpy(&w, raw, 4);
          decode_e5b9g9r9_ref(w, out);
          break;
        }
        case 166:
          for (uint32_t c = 0; c < 4; ++c) {
            uint16_t h = 0;
            std::memcpy(&h, raw + c * 2, 2);
            out[c] = unorm_ref_bits((h >> 6) & 0x3ffu, 10);
          }
          break;
        default:
          break;
      }
    };
    auto wantAt = [&](uint32_t fmt, uint32_t bpp, uint32_t layer, uint32_t x,
                      uint32_t y, uint32_t out[4]) {
      uint8_t raw[16] = {0};
      fillRaw(fmt, layer, x, y, raw, bpp);
      decodeGen(fmt, raw, out);
    };
    auto writeImage = [&](uint64_t base, uint32_t fmt, uint32_t bpp,
                          uint32_t w, uint32_t h, uint32_t pitch,
                          uint32_t layers) {
      for (uint32_t layer = 0; layer < layers; ++layer)
        for (uint32_t y = 0; y < h; ++y)
          for (uint32_t x = 0; x < w; ++x) {
            uint8_t raw[16] = {0};
            fillRaw(fmt, layer, x, y, raw, bpp);
            putBytes(base + static_cast<uint64_t>(layer) * pitch * h +
                         y * pitch + x * bpp, raw, bpp);
          }
    };
    auto sameWords = [](const Sample &s, uint32_t lane, const uint32_t w[4]) {
      return s.r[lane] == w[0] && s.g[lane] == w[1] &&
             s.b[lane] == w[2] && s.a[lane] == w[3];
    };
    for (uint32_t si = 0; si < sizeof(specs) / sizeof(specs[0]); ++si) {
      const GenSpec &sp = specs[si];
      const uint64_t base = 0x60000 + si * 0x1000;
      const uint32_t arrW = 3, arrH = 2, arrLayers = 3;
      const uint32_t arrPitch = arrW * sp.bpp;
      const uint32_t cubeW = 2, cubeH = 2, cubeLayers = 6;
      const uint32_t cubePitch = cubeW * sp.bpp;
      const uint32_t carrLayers = 12;
      const uint64_t cubeBase = base + 0x800;
      const uint64_t carrBase = base + 0x1000;
      writeImage(base, sp.fmt, sp.bpp, arrW, arrH, arrPitch, arrLayers);
      writeImage(cubeBase, sp.fmt, sp.bpp, cubeW, cubeH, cubePitch,
                 cubeLayers);
      writeImage(carrBase, sp.fmt, sp.bpp, cubeW, cubeH, cubePitch,
                 carrLayers);

      char label[128];
      uint32_t gu[32]{}, gv[32]{}, gz[32]{}, gl[32]{}, gmark[32]{};
      // 2D-array TEX (layers 0..2, mixed texel coordinates).
      Desc da;
      da.base = base; da.width = arrW; da.height = arrH;
      da.pitch = arrPitch; da.format = sp.fmt; da.mipCount = 1;
      da.layerCount = arrLayers; da.flags = 1u << 7; da.filter = 0;
      writeDesc(0x900, da);
      pulseInvalidate();
      const uint32_t ax[3] = {0, 2, 1};
      const uint32_t ay[3] = {0, 1, 0};
      for (uint32_t l = 0; l < 3; ++l) {
        float fu = (static_cast<float>(ax[l]) + 0.5f) / arrW;
        float fv = (static_cast<float>(ay[l]) + 0.5f) / arrH;
        std::memcpy(&gu[l], &fu, 4);
        std::memcpy(&gv[l], &fv, 4);
        gl[l] = f2b(static_cast<float>(l));
      }
      Sample atex = runTmu(false, 0x900, 0x7, gu, gv, 200000, false, nullptr,
                           nullptr, false, nullptr, nullptr, nullptr,
                           nullptr, gl);
      bool ok = !atex.fault;
      for (uint32_t l = 0; l < 3 && ok; ++l) {
        uint32_t want[4];
        wantAt(sp.fmt, sp.bpp, l, ax[l], ay[l], want);
        if (!sameWords(atex, l, want)) ok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s 2D-array TEX exact", sp.fmt, sp.name);
      check(ok, label);

      // 2D-array TLD per layer.
      for (uint32_t l = 0; l < 3; ++l) {
        gu[l] = ax[l]; gv[l] = ay[l]; gl[l] = l;
      }
      Sample atld = runTmu(true, 0x900, 0x7, gu, gv, 200000, false, nullptr,
                           nullptr, false, nullptr, nullptr, nullptr,
                           nullptr, gl);
      ok = !atld.fault;
      for (uint32_t l = 0; l < 3 && ok; ++l) {
        uint32_t want[4];
        wantAt(sp.fmt, sp.bpp, l, ax[l], ay[l], want);
        if (!sameWords(atld, l, want)) ok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s 2D-array TLD exact", sp.fmt, sp.name);
      check(ok, label);

      // Cube TEX six axis directions -> faces 0..5 centres (1,1).
      Desc dc;
      dc.base = cubeBase; dc.width = cubeW; dc.height = cubeH;
      dc.pitch = cubePitch; dc.format = sp.fmt; dc.mipCount = 1;
      dc.layerCount = cubeLayers; dc.flags = 1u << 27; dc.filter = 0;
      writeDesc(0x900, dc);
      pulseInvalidate();
      const float dirs[6][3] = {{1, 0, 0},  {-1, 0, 0}, {0, 1, 0},
                                {0, -1, 0}, {0, 0, 1},  {0, 0, -1}};
      for (uint32_t f = 0; f < 6; ++f) {
        gu[f] = f2b(dirs[f][0]);
        gv[f] = f2b(dirs[f][1]);
        gz[f] = f2b(dirs[f][2]);
      }
      Sample ctex = runTmu(false, 0x900, 0x3f, gu, gv, 200000, false,
                           nullptr, nullptr, false, nullptr, nullptr,
                           nullptr, nullptr, nullptr, gz);
      ok = !ctex.fault;
      for (uint32_t f = 0; f < 6 && ok; ++f) {
        uint32_t want[4];
        wantAt(sp.fmt, sp.bpp, f, 1, 1, want);
        if (!sameWords(ctex, f, want)) ok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s cube TEX face exact", sp.fmt, sp.name);
      check(ok, label);

      // VK_EXT_non_seamless_cube_map generic cube: direction (1,0,-1) on
      // +X gives s=1.0 (raw x=2 on a 2x2 face), so non-seamless clamp /
      // repeat / border modes resolve inside face 0 while seamless crosses.
      {
        const uint32_t masks[3] = {0x1, 0x1, 0x1};
        const uint32_t wraps[3] = {0, 1, 3};
        const uint32_t borders[3] = {0, 0, 2};
        const uint32_t ex[3] = {1, 0, 0};
        const uint32_t ey[3] = {1, 1, 1};
        gu[0] = f2b(1.0f); gv[0] = f2b(0.0f); gz[0] = f2b(-1.0f);
        gl[0] = 0;
        bool nsok = true;
        for (int ci = 0; ci < 3 && nsok; ++ci) {
          Desc dns = dc;
          dns.flags = (1u << 27) | (1u << 29) | (borders[ci] << 2);
          dns.wrapU = wraps[ci];
          dns.wrapV = wraps[ci];
          writeDesc(0x900, dns);
          pulseInvalidate();
          Sample sns = runTmu(false, 0x900, masks[ci], gu, gv, 200000, false,
                              nullptr, nullptr, false, nullptr, nullptr,
                              nullptr, nullptr, gl, gz);
          if (sns.fault) {
            nsok = false;
            break;
          }
          uint32_t want[4];
          if (ci < 2) {
            wantAt(sp.fmt, sp.bpp, 0, ex[ci], ey[ci], want);
          } else {
            const bool is_int = (sp.fmt == 132 || sp.fmt == 133);
            const uint32_t one = is_int ? 1u : f2b(1.0f);
            want[0] = want[1] = want[2] = want[3] = one;
          }
          if (!sameWords(sns, 0, want)) nsok = false;
        }
        std::snprintf(label, sizeof(label),
                      "generic %u %s cube non-seamless clamp/repeat/border",
                      sp.fmt, sp.name);
        check(nsok, label);
      }

      // Cube TLD selector 4 flattened face/layer fetch.
      for (uint32_t f = 0; f < 6; ++f) {
        gu[f] = 1; gv[f] = 0; gmark[f] = 4u; gz[f] = f; gl[f] = 0;
      }
      Sample ctld = runTmu(true, 0x900, 0x3f, gu, gv, 200000, false, gmark,
                           nullptr, false, nullptr, nullptr, nullptr,
                           nullptr, nullptr, gz);
      ok = !ctld.fault;
      for (uint32_t f = 0; f < 6 && ok; ++f) {
        uint32_t want[4];
        wantAt(sp.fmt, sp.bpp, f, 1, 0, want);
        if (!sameWords(ctld, f, want)) ok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s cube TLD exact", sp.fmt, sp.name);
      check(ok, label);

      // Cube-array TEX: cube index 0/1 selects layers f / f+6.
      Desc dca = dc;
      dca.base = carrBase; dca.layerCount = carrLayers;
      dca.flags = (1u << 27) | (1u << 7);
      writeDesc(0x900, dca);
      pulseInvalidate();
      for (uint32_t l = 0; l < 12; ++l) {
        const uint32_t f = l % 6;
        gu[l] = f2b(dirs[f][0]);
        gv[l] = f2b(dirs[f][1]);
        gz[l] = f2b(dirs[f][2]);
        gl[l] = f2b(static_cast<float>(l / 6));
      }
      Sample catex = runTmu(false, 0x900, 0xfff, gu, gv, 200000, false,
                            nullptr, nullptr, false, nullptr, nullptr,
                            nullptr, nullptr, gl, gz);
      ok = !catex.fault;
      for (uint32_t l = 0; l < 12 && ok; ++l) {
        uint32_t want[4];
        wantAt(sp.fmt, sp.bpp, l, 1, 1, want);
        if (!sameWords(catex, l, want)) ok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s cube-array TEX exact", sp.fmt, sp.name);
      check(ok, label);

      // Cube-array TLD flattened layer 0..11.
      for (uint32_t l = 0; l < 12; ++l) {
        gu[l] = 1; gv[l] = 0; gmark[l] = 4u; gz[l] = l; gl[l] = 0;
      }
      Sample catld = runTmu(true, 0x900, 0xfff, gu, gv, 200000, false,
                            gmark, nullptr, false, nullptr, nullptr,
                            nullptr, nullptr, nullptr, gz);
      ok = !catld.fault;
      for (uint32_t l = 0; l < 12 && ok; ++l) {
        uint32_t want[4];
        wantAt(sp.fmt, sp.bpp, l, 1, 0, want);
        if (!sameWords(catld, l, want)) ok = false;
      }
      std::snprintf(label, sizeof(label),
                    "generic %u %s cube-array TLD exact", sp.fmt, sp.name);
      check(ok, label);
    }

    // Array addressing modes (independent of layer indexing) on R8G8_UNORM
    // and integer border values on R8G8_UINT.
    {
      const uint64_t base = 0x6e000;
      const uint32_t bpp = 2, w = 3, h = 2, pitch = w * bpp;
      Desc da;
      da.base = base; da.width = w; da.height = h; da.pitch = pitch;
      da.format = 155; da.mipCount = 1; da.layerCount = 2;
      da.flags = 1u << 7; da.filter = 0; da.wrapU = 1; da.wrapV = 1;
      for (uint32_t l = 0; l < 2; ++l)
        for (uint32_t y = 0; y < h; ++y)
          for (uint32_t x = 0; x < w; ++x) {
            uint8_t raw[2] = {
                static_cast<uint8_t>(20 + l * 50 + x * 9 + y * 3),
                static_cast<uint8_t>(180 - l * 40 + x * 5 - y * 7)};
            putBytes(base + l * pitch * h + y * pitch + x * bpp, raw, 2);
          }
      writeDesc(0x900, da);
      pulseInvalidate();
      uint32_t u[32]{}, v[32]{}, lyr[32]{};
      float fu = -0.25f, fv = 1.25f;  // repeat -> (.75,.25) -> x2,y0
      u[0] = f2b(fu); v[0] = f2b(fv); lyr[0] = f2b(1.0f);
      Sample r = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        lyr);
      uint8_t raw[2] = {
          static_cast<uint8_t>(20 + 1 * 50 + 2 * 9 + 0 * 3),
          static_cast<uint8_t>(180 - 1 * 40 + 2 * 5 - 0 * 7)};
      check(!r.fault && r.r[0] == unorm_ref_bits(raw[0], 8) &&
                r.g[0] == unorm_ref_bits(raw[1], 8) && r.b[0] == 0 &&
                r.a[0] == f2b(1.0f),
            "generic array R8G8_UNORM repeat layer addressing exact");

      Desc dab = da;
      dab.wrapU = 3; dab.wrapV = 3; dab.flags = (1u << 7) | (2u << 2);
      writeDesc(0x900, dab);
      pulseInvalidate();
      float bu = -0.2f, bv = 0.5f;
      u[0] = f2b(bu); v[0] = f2b(bv); lyr[0] = f2b(0.0f);
      Sample bw = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         lyr);
      check(!bw.fault && bw.r[0] == f2b(1.0f) && bw.g[0] == f2b(1.0f) &&
                bw.b[0] == f2b(1.0f) && bw.a[0] == f2b(1.0f),
            "generic array R8G8_UNORM border white exact");

      Desc dai = da;
      dai.format = 132; dai.wrapU = 3; dai.wrapV = 3;
      dai.flags = (1u << 7);  // transparent black integer border
      writeDesc(0x900, dai);
      pulseInvalidate();
      Sample bi = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         lyr);
      check(!bi.fault && bi.r[0] == 0 && bi.g[0] == 0 && bi.b[0] == 0 &&
                bi.a[0] == 0,
            "generic array R8G8_UINT border transparent exact");
    }

    // Additive layer-stride mode (single-mip view whose base points at the
    // view mip inside the first layer; MIP_STRIDE is the full layer stride).
    {
      const uint64_t base = 0x6f000;
      Desc dl;
      dl.base = base; dl.width = 2; dl.height = 2; dl.pitch = 4;
      dl.format = 155; dl.mipCount = 1; dl.layerCount = 2;
      dl.flags = 1u << 7; dl.filter = 0;
      dl.layerStrideMode = true; dl.mipStride = 0x40;
      for (uint32_t l = 0; l < 2; ++l)
        for (uint32_t y = 0; y < 2; ++y)
          for (uint32_t x = 0; x < 2; ++x) {
            uint8_t raw[2] = {static_cast<uint8_t>(11 + l * 60 + x * 5 + y),
                              static_cast<uint8_t>(200 - l * 50 + x * 7)};
            putBytes(base + l * 0x40 + y * 4 + x * 2, raw, 2);
          }
      writeDesc(0x900, dl);
      pulseInvalidate();
      uint32_t u[32]{}, v[32]{}, lyr[32]{};
      u[0] = 1; v[0] = 1; lyr[0] = 1;
      Sample r = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        lyr);
      uint8_t raw[2] = {static_cast<uint8_t>(11 + 1 * 60 + 1 * 5 + 1),
                        static_cast<uint8_t>(200 - 1 * 50 + 1 * 7)};
      check(!r.fault && r.r[0] == unorm_ref_bits(raw[0], 8) &&
                r.g[0] == unorm_ref_bits(raw[1], 8) && r.b[0] == 0 &&
                r.a[0] == f2b(1.0f),
            "generic array layer-stride mode TLD layer 1 exact");
    }

    // Generic array/cube loud faults: descriptor validation code 1 and
    // out-of-range layer/cube-index faults code 3.
    {
      Desc b;
      b.base = 0x70000; b.width = 2; b.height = 2; b.pitch = 32;
      b.format = 153; b.mipCount = 1; b.layerCount = 2;
      b.flags = 1u << 7; b.filter = 0;
      uint32_t u[32]{}, v[32]{}, lyr[32]{};
      u[0] = 0; v[0] = 0;
      struct BadGen { Desc d; bool tld; const char *what; };
      Desc lin = b; lin.filter = 1;
      Desc aniso = b; aniso.flags |= 1u << 4;
      Desc tri = b; tri.flags |= 1u;
      Desc mip = b; mip.mipCount = 2;
      Desc vol = b; vol.flags = 1u << 28; vol.layerCount = 2;
      Desc arr0 = b; arr0.layerCount = 0;
      Desc arrbig = b; arrbig.layerCount = 257;
      Desc lstr0 = b; lstr0.layerStrideMode = true; lstr0.mipStride = 0;
      Desc cube = b; cube.flags = 1u << 27; cube.layerCount = 5;
      Desc cubesq = b; cubesq.flags = 1u << 27; cubesq.layerCount = 6;
      cubesq.height = 1; cubesq.pitch = 32;
      Desc cubearr = b; cubearr.flags = (1u << 27) | (1u << 7);
      cubearr.layerCount = 7;
      Desc cmp = b; cmp.flags |= 1u << 6;
      Desc red = b; red.flags |= 1u << 16;
      BadGen bads[] = {
          {lin, false, "generic array linear filter"},
          {aniso, false, "generic array anisotropy"},
          {tri, false, "generic array trilinear"},
          {mip, false, "generic array multi-mip"},
          {vol, false, "generic volume flag"},
          {arr0, false, "generic array layer count 0"},
          {arrbig, false, "generic array layer count 257"},
          {lstr0, false, "generic layer-stride without stride"},
          {cube, false, "generic cube layer count 5"},
          {cubesq, false, "generic non-square cube"},
          {cubearr, false, "generic cube array layer count 7"},
          {cmp, false, "generic array compare"},
          {red, false, "generic array min/max reduction"},
      };
      char label[128];
      for (const BadGen &bg : bads) {
        writeDesc(0x900, bg.d);
        pulseInvalidate();
        Sample r = runTmu(bg.tld, 0x900, 0x1, u, v, 200000, false, nullptr,
                          nullptr, false, nullptr, nullptr, nullptr, nullptr,
                          lyr);
        std::snprintf(label, sizeof(label), "%s faults code 1", bg.what);
        check(r.fault && r.code == 1, label);
      }
      // Valid array descriptor with layer 2 of 2 faults code 3 (TEX/TLD).
      writeDesc(0x900, b);
      pulseInvalidate();
      u[0] = f2b(0.25f); v[0] = f2b(0.25f); lyr[0] = f2b(2.0f);
      Sample f1 = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         lyr);
      check(f1.fault && f1.code == 3,
            "generic array TEX layer 2 of 2 faults code 3");
      u[0] = 0; v[0] = 0; lyr[0] = 2;
      Sample f2 = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         lyr);
      check(f2.fault && f2.code == 3,
            "generic array TLD layer 2 of 2 faults code 3");
      lyr[0] = static_cast<uint32_t>(-1);
      Sample f3 = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         lyr);
      check(f3.fault && f3.code == 3,
            "generic array TLD negative layer faults code 3");
      // Cube array index and flattened layer bounds fault code 3.
      Desc cb = b; cb.width = 2; cb.height = 2; cb.pitch = 32;
      cb.flags = (1u << 27) | (1u << 7); cb.layerCount = 12;
      cb.format = 153;
      writeDesc(0x900, cb);
      pulseInvalidate();
      uint32_t u3[32]{}, v3[32]{}, z3[32]{}, l3[32]{}, mark[32]{};
      u3[0] = f2b(1.0f); v3[0] = 0; z3[0] = 0; l3[0] = f2b(2.0f);
      Sample fc = runTmu(false, 0x900, 0x1, u3, v3, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         l3, z3);
      check(fc.fault && fc.code == 3,
            "generic cube-array TEX cube index 2 of 2 faults code 3");
      u3[0] = 0; v3[0] = 0; z3[0] = 12; mark[0] = 4u; l3[0] = 0;
      Sample ft = runTmu(true, 0x900, 0x1, u3, v3, 200000, false, mark,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         nullptr, z3);
      check(ft.fault && ft.code == 3,
            "generic cube-array TLD layer 12 of 12 faults code 3");
      // Zero cube direction faults code 3.
      Sample fz = runTmu(false, 0x900, 0x1, u3, v3, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         l3, z3);
      check(fz.fault && fz.code == 3,
            "generic cube zero direction faults code 3");
    }
  }
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VTextureUnit;
  initPointers();

  dut->reset = 1;
  dut->clock = 0;
  dut->io_req_valid = 0;
  dut->io_resp_ready = 1;
  dut->io_invalidate = 0;
  dut->io_perfClear = 0;
  dut->io_mem_req_ready = 1;
  for (int i = 0; i < 64; i++) {
    memInputs(); dut->clock = 0; dut->eval();
    dut->clock = 1; dut->eval(); cycles++;
  }
  dut->reset = 0;
  memInputs(); dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval(); cycles++;

  // 4x4 image.  Every texel is distinct so index errors are visible.
  Desc d;
  d.base = 0x1000; d.width = 4; d.height = 4; d.pitch = 16;
  for (uint32_t y = 0; y < 4; y++) {
    for (uint32_t x = 0; x < 4; x++) {
      putTexel(d.base, d.pitch, x, y,
               static_cast<uint8_t>(x * 60 + y * 3),
               static_cast<uint8_t>(y * 60 + x * 3),
               static_cast<uint8_t>(x * 20 + y * 20),
               static_cast<uint8_t>(255 - x - y));
    }
  }
  writeDesc(0x900, d);

  uint32_t u[32]{}, v[32]{};
  float us[5] = {0.0f, 0.25f, 0.5f, 0.75f, 0.999f};
  for (int l = 0; l < 5; l++) {
    std::memcpy(&u[l], &us[l], 4);
    float z = 0.0f;
    std::memcpy(&v[l], &z, 4);
  }
  runModelCase("nearest clamp indices", d, false, false, 0x1f, u, v);

  // Repeat: negative and >1 coordinates use the fractional part.
  float ru[5] = {-0.25f, 1.25f, -1.0f, 0.999f, 2.75f};
  for (int l = 0; l < 5; l++) {
    std::memcpy(&u[l], &ru[l], 4);
    float z = 0.0f;
    std::memcpy(&v[l], &z, 4);
  }
  Desc dr = d; dr.wrapU = 1; dr.wrapV = 1;
  writeDesc(0x900, dr);
  pulseInvalidate();
  runModelCase("nearest repeat indices", dr, false, false, 0x1f, u, v);
  writeDesc(0x900, d);
  pulseInvalidate();

  // TLD fetch of four texels and one out-of-range fault.
  for (int l = 0; l < 4; l++) {
    int x = l, y = 3 - l;
    std::memcpy(&u[l], &x, 4);
    std::memcpy(&v[l], &y, 4);
  }
  runModelCase("TLD integer fetch", d, true, false, 0xf, u, v);
  int oob = 4;
  std::memcpy(&u[0], &oob, 4);
  std::memcpy(&v[0], &oob, 4);
  Sample oobRes = runTmu(true, 0x900, 0x1, u, v);
  check(oobRes.fault && oobRes.code == 3, "TLD out-of-range faults code 3");

  // Multisampled 2D TLD fetch: sample count in MIP_COUNT high 16 bits,
  // rowPitch = width * bpp * samples, per-lane sample index in ra+7.  The
  // image layout stores N samples contiguously per pixel.
  {
    Desc dm;
    dm.base = 0x10000; dm.width = 8; dm.height = 8;
    dm.pitch = dm.width * 4 * 4; dm.mipCount = 1; dm.layerCount = 4;
    dm.filter = 0; dm.format = 0; dm.flags = 0;
    for (uint32_t y = 0; y < dm.height; y++)
      for (uint32_t x = 0; x < dm.width; x++)
        for (uint32_t sm = 0; sm < 4; sm++)
          putTexel(dm.base, dm.pitch, x * 4 + sm, y,
                   static_cast<uint8_t>(x * 40 + y * 7 + sm * 90),
                   static_cast<uint8_t>(x * 90 + y * 11 + sm * 30 + 5),
                   static_cast<uint8_t>(x * 13 + y * 60 + sm * 70 + 9),
                   255);
    writeDesc(0x900, dm);
    pulseInvalidate();
    uint32_t mu[32]{}, mv[32]{}, ml[32]{};
    for (int l = 0; l < 4; l++) {
      int x = l + 1, y = 3 - l, sm = (l * 3) & 3;
      std::memcpy(&mu[l], &x, 4);
      std::memcpy(&mv[l], &y, 4);
      std::memcpy(&ml[l], &sm, 4);
    }
    Sample ms = runTmu(true, 0x900, 0xf, mu, mv, 200000, false, nullptr,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       ml);
    check(!ms.fault, "4x multisampled TLD fetch accepted");
    bool ms_ok = true;
    for (int l = 0; l < 4; l++) {
      int x = l + 1, y = 3 - l, sm = (l * 3) & 3;
      uint8_t r = static_cast<uint8_t>(x * 40 + y * 7 + sm * 90);
      uint8_t g = static_cast<uint8_t>(x * 90 + y * 11 + sm * 30 + 5);
      uint8_t b = static_cast<uint8_t>(x * 13 + y * 60 + sm * 70 + 9);
      if (ms.r[l] != f2b(r / 255.0f) || ms.g[l] != f2b(g / 255.0f) ||
          ms.b[l] != f2b(b / 255.0f) || ms.a[l] != f2b(1.0f))
        ms_ok = false;
    }
    check(ms_ok, "4x multisampled TLD fetch selects each sample exactly");

    Desc dm8 = dm; dm8.layerCount = 8; dm8.pitch = dm8.width * 4 * 8;
    for (uint32_t y = 0; y < dm8.height; y++)
      for (uint32_t x = 0; x < dm8.width; x++)
        for (uint32_t sm = 0; sm < 8; sm++)
          putTexel(dm8.base, dm8.pitch, x * 8 + sm, y,
                   static_cast<uint8_t>(x * 31 + y * 5 + sm * 23 + 1),
                   static_cast<uint8_t>(x * 17 + y * 43 + sm * 11 + 2),
                   static_cast<uint8_t>(x * 7 + y * 29 + sm * 37 + 3),
                   255);
    writeDesc(0x900, dm8);
    pulseInvalidate();
    for (int l = 0; l < 4; l++) {
      int x = 6 - l, y = l, sm = (l * 5 + 3) & 7;
      std::memcpy(&mu[l], &x, 4);
      std::memcpy(&mv[l], &y, 4);
      std::memcpy(&ml[l], &sm, 4);
    }
    Sample ms8 = runTmu(true, 0x900, 0xf, mu, mv, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        ml);
    check(!ms8.fault, "8x multisampled TLD fetch accepted");
    bool ms8_ok = true;
    for (int l = 0; l < 4; l++) {
      int x = 6 - l, y = l, sm = (l * 5 + 3) & 7;
      uint8_t r = static_cast<uint8_t>(x * 31 + y * 5 + sm * 23 + 1);
      uint8_t g = static_cast<uint8_t>(x * 17 + y * 43 + sm * 11 + 2);
      uint8_t b = static_cast<uint8_t>(x * 7 + y * 29 + sm * 37 + 3);
      if (ms8.r[l] != f2b(r / 255.0f) ||
          ms8.g[l] != f2b(g / 255.0f) ||
          ms8.b[l] != f2b(b / 255.0f) ||
          ms8.a[l] != f2b(1.0f))
        ms8_ok = false;
    }
    check(ms8_ok, "8x multisampled TLD fetch selects samples 0..7 exactly");

    // Integer multisampled formats (RGBA8_UINT / RGBA8_SINT).
    for (uint32_t fmt = 2; fmt <= 3; fmt++) {
      Desc dmi = dm; dmi.format = fmt;
      for (uint32_t y = 0; y < dmi.height; y++)
        for (uint32_t x = 0; x < dmi.width; x++)
          for (uint32_t sm = 0; sm < 4; sm++)
            putTexel(dmi.base, dmi.pitch, x * 4 + sm, y,
                     static_cast<uint8_t>(x * 19 + y * 23 + sm * 71 + 7),
                     static_cast<uint8_t>(x * 53 + y * 3 + sm * 37 + 11),
                     static_cast<uint8_t>(x * 29 + y * 41 + sm * 13 + 17),
                     200);
      writeDesc(0x900, dmi);
      pulseInvalidate();
      for (int l = 0; l < 4; l++) {
        int x = (l * 2) & 7, y = l + 2, sm = l & 3;
        std::memcpy(&mu[l], &x, 4);
        std::memcpy(&mv[l], &y, 4);
        std::memcpy(&ml[l], &sm, 4);
      }
      Sample msi = runTmu(true, 0x900, 0xf, mu, mv, 200000, false, nullptr,
                          nullptr, false, nullptr, nullptr, nullptr, nullptr,
                          ml);
      check(!msi.fault, fmt == 2 ? "4x usampler2DMS integer TLD fetch accepted"
                                 : "4x isampler2DMS integer TLD fetch accepted");
      bool mi_ok = true;
      for (int l = 0; l < 4; l++) {
        int x = (l * 2) & 7, y = l + 2, sm = l & 3;
        const uint8_t bytes[4] = {
            static_cast<uint8_t>(x * 19 + y * 23 + sm * 71 + 7),
            static_cast<uint8_t>(x * 53 + y * 3 + sm * 37 + 11),
            static_cast<uint8_t>(x * 29 + y * 41 + sm * 13 + 17), 200};
        for (int c = 0; c < 4; c++) {
          const uint32_t want =
              fmt == 2
                  ? static_cast<uint32_t>(bytes[c])
                  : static_cast<uint32_t>(
                        static_cast<int32_t>(static_cast<int8_t>(bytes[c])));
          const uint32_t got = c == 0 ? msi.r[l] : c == 1 ? msi.g[l]
                               : c == 2 ? msi.b[l] : msi.a[l];
          if (got != want) mi_ok = false;
        }
      }
      check(mi_ok, fmt == 2 ? "RGBA8_UINT MSAA fetch zero-extends channels"
                            : "RGBA8_SINT MSAA fetch sign-extends channels");
    }

    // Deterministic multisampled descriptor faults.
    writeDesc(0x900, dm);
    pulseInvalidate();
    for (int l = 0; l < 4; l++) {
      int x = 0, y = 0;
      std::memcpy(&mu[l], &x, 4);
      std::memcpy(&mv[l], &y, 4);
    }
    Sample ms_tex = runTmu(false, 0x900, 0x1, mu, mv);
    check(ms_tex.fault && ms_tex.code == 1,
          "multisampled descriptor rejects TEX (TLD fetch only)");
    int bad_samples[2] = {4, -1};
    for (int bs : bad_samples) {
      uint32_t bad_l[32]{};
      bad_l[0] = static_cast<uint32_t>(bs);
      Sample ms_bad = runTmu(true, 0x900, 0x1, mu, mv, 200000, false, nullptr,
                             nullptr, false, nullptr, nullptr, nullptr,
                             nullptr, bad_l);
      check(ms_bad.fault && ms_bad.code == 3,
            bs == 4 ? "sample index 4 of 4 faults code 3"
                    : "negative sample index faults code 3");
    }
    Desc dmp = dm; dmp.pitch = 32;
    writeDesc(0x900, dmp);
    pulseInvalidate();
    Sample ms_badpitch = runTmu(true, 0x900, 0x1, mu, mv);
    check(ms_badpitch.fault && ms_badpitch.code == 1,
          "multisampled descriptor with wrong rowPitch faults code 1");
    Desc dmf = dm; dmf.filter = 1;
    writeDesc(0x900, dmf);
    pulseInvalidate();
    Sample ms_badf = runTmu(true, 0x900, 0x1, mu, mv);
    check(ms_badf.fault && ms_badf.code == 1,
          "multisampled descriptor with linear filter faults code 1");
    Desc dmm = dm; dmm.mipCount = 2;
    writeDesc(0x900, dmm);
    pulseInvalidate();
    Sample ms_badm = runTmu(true, 0x900, 0x1, mu, mv);
    check(ms_badm.fault && ms_badm.code == 1,
          "multisampled descriptor with two mips faults code 1");
  }

  // Bilinear at clamp edges and interior.
  float bu[5] = {0.0f, 0.1f, 0.5f, 0.9f, 1.0f};
  float bv[5] = {0.0f, 0.9f, 0.5f, 0.1f, 1.0f};
  for (int l = 0; l < 5; l++) {
    std::memcpy(&u[l], &bu[l], 4);
    std::memcpy(&v[l], &bv[l], 4);
  }
  Desc db = d; db.filter = 1;
  writeDesc(0x900, db);
  pulseInvalidate();
  runModelCase("bilinear clamp", db, false, true, 0x1f, u, v);

  float br[5] = {-0.25f, 1.25f, 0.5f, 2.75f, -1.0f};
  for (int l = 0; l < 5; l++) {
    std::memcpy(&u[l], &br[l], 4);
    float z = 0.9f;
    std::memcpy(&v[l], &z, 4);
  }
  Desc dbr = db; dbr.wrapU = 1; dbr.wrapV = 1;
  writeDesc(0x900, dbr);
  pulseInvalidate();
  runModelCase("bilinear repeat", dbr, false, true, 0x1f, u, v);

  // Exact non-trivial channel blend at the pixel corner: 0.5,0.5 selects
  // four distinct texels with tx=ty=0.5 (v = (h0*32768 + h1*32768) + 2^31).
  for (int l = 0; l < 1; l++) {
    float h = 0.5f;
    std::memcpy(&u[l], &h, 4);
    std::memcpy(&v[l], &h, 4);
  }
  writeDesc(0x900, db);
  pulseInvalidate();
  runModelCase("bilinear exact channel blend", db, false, true, 0x1, u, v);

  // Invalid descriptor (filter 2) faults with code 1.
  Desc bad = d; bad.filter = 2;
  writeDesc(0x900, bad);
  pulseInvalidate();
  Sample badRes = runTmu(false, 0x900, 0x1, u, v);
  check(badRes.fault && badRes.code == 1, "invalid descriptor faults code 1");
  writeDesc(0x900, d);
  pulseInvalidate();

  // ------------------------------------------------------------------
  // G6.6c: mip selection, trilinear, descriptor LOD bias, sRGB, rejection.
  // ------------------------------------------------------------------
  Desc dm = d;
  dm.base = 0x4000; dm.width = 8; dm.height = 8; dm.pitch = 32;
  dm.mipCount = 4; dm.mipStride = 0; dm.flags = 15u << 23;
  // Distinct content per level so a wrong mip selection cannot pass.
  for (uint32_t y = 0; y < 8; y++)
    for (uint32_t x = 0; x < 8; x++)
      putTexel(dm.base, dm.pitch, x, y,
               static_cast<uint8_t>(20 + x * 4 + y * 2),
               static_cast<uint8_t>(200 - x * 3 - y),
               static_cast<uint8_t>(x * 16 + y * 8), 255);
  {
    Level l1 = levelOf(dm, 1), l2 = levelOf(dm, 2), l3 = levelOf(dm, 3);
    for (uint32_t y = 0; y < l1.h; y++)
      for (uint32_t x = 0; x < l1.w; x++)
        putTexel(l1.base, l1.pitch, x, y,
                 static_cast<uint8_t>(80 + x), static_cast<uint8_t>(90 + y),
                 120, 200);
    for (uint32_t y = 0; y < l2.h; y++)
      for (uint32_t x = 0; x < l2.w; x++)
        putTexel(l2.base, l2.pitch, x, y,
                 static_cast<uint8_t>(160 + x), 170,
                 static_cast<uint8_t>(180 + y), 190);
    putTexel(l3.base, l3.pitch, 0, 0, 240, 241, 242, 243);
  }
  writeDesc(0x900, dm);
  pulseInvalidate();

  float mlod[10] = {0.0f, 0.4f, 0.6f, 1.0f, 1.4f, 1.6f, 2.0f, 2.6f, 3.0f,
                    3.7f};
  uint32_t lodBits[32]{};
  for (int l = 0; l < 10; l++) std::memcpy(&lodBits[l], &mlod[l], 4);
  float mu = 0.3f, mv = 0.7f;
  for (int l = 0; l < 10; l++) {
    std::memcpy(&u[l], &mu, 4);
    std::memcpy(&v[l], &mv, 4);
  }
  runModelCase("TXL nearest mip selection", dm, false, false, 0x3ff, u, v,
               true, lodBits);

  // TLD explicit integer mip selection via the imm18/req.bias Lod operand.
  // All lanes fetch level 0..3 at (0,0); distinct per-level colours prove the
  // selected level, address base and dimension bounds.  Out-of-range Lod
  // (4 and -1) faults code 3.
  {
    uint32_t tldLodBits[32]{};
    uint32_t tldU[32]{}, tldV[32]{};
    for (int l = 0; l < 32; l++) {
      tldLodBits[l] = static_cast<uint32_t>(l % 4);
      tldU[l] = 0;
      tldV[l] = 0;
    }
    runModelCase("TLD explicit mip selection", dm, true, false, 0xffffffffu,
                 tldU, tldV, false, nullptr, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr,
                 tldLodBits);
    uint32_t badLod[32]{};
    badLod[0] = 4;
    Sample hi = runTmu(true, 0x900, 0x1, tldU, tldV, 200000, false, nullptr,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       nullptr, nullptr, false, nullptr, nullptr, badLod);
    check(hi.fault && hi.code == 3, "TLD Lod 4 of 4 faults code 3");
    badLod[0] = 0xffffffffu;
    Sample lo = runTmu(true, 0x900, 0x1, tldU, tldV, 200000, false, nullptr,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       nullptr, nullptr, false, nullptr, nullptr, badLod);
    check(lo.fault && lo.code == 3, "TLD Lod -1 faults code 3");
  }

  Desc dmt = dm;
  dmt.filter = 1; dmt.flags = 2u | (15u << 23);  // trilinear
  writeDesc(0x900, dmt);
  pulseInvalidate();
  runModelCase("TXL trilinear mip blend", dmt, false, true, 0x3ff, u, v, true,
               lodBits);

  // G6.6f: implicit LOD from derivatives over the same four-level ladder.
  // rho = |d|*8, so these magnitudes select LOD 0,0,0.5,1,1.5,2,2.5,3.
  {
    const float mags[8] = {0.0625f, 0.125f, 0.1875f, 0.25f,
                           0.375f, 0.5f, 0.75f, 1.0f};
    uint32_t dxu[32]{}, dxv[32]{}, dyu[32]{}, dyv[32]{};
    for (int l = 0; l < 8; l++) std::memcpy(&dxu[l], &mags[l], 4);
    for (int l = 5; l < 10; l++) {
      // The same magnitudes on ddy_v, negative: |d| is what matters.
      const float neg = -mags[l - 5];
      std::memcpy(&dyv[l], &neg, 4);
    }
    float gu = 0.3f, gv = 0.7f;
    for (int l = 0; l < 10; l++) {
      std::memcpy(&u[l], &gu, 4);
      std::memcpy(&v[l], &gv, 4);
    }
    Desc dmn = dm;
    dmn.filter = 0;
    dmn.flags = 15u << 23;  // no maxLod clamp
    writeDesc(0x900, dmn);
    pulseInvalidate();
    runModelCase("TEX.GRAD nearest implicit mip", dmn, false, false, 0x3ff,
                 u, v, false, nullptr, nullptr, true, dxu, dxv, dyu, dyv);

    Desc dmg = dm;
    dmg.filter = 1;
    dmg.flags = 2u | (15u << 23);
    writeDesc(0x900, dmg);
    pulseInvalidate();
    runModelCase("TEX.GRAD trilinear implicit mip", dmg, false, true, 0x3ff,
                 u, v, false, nullptr, nullptr, true, dxu, dxv, dyu, dyv);
    // Mix ddx_u and the negative ddy_v magnitudes across lanes.
    for (int l = 5; l < 10; l++) dxu[l] = 0;
    runModelCase("TEX.GRAD negative derivative magnitude", dmg, false, true,
                 0x3ff, u, v, false, nullptr, nullptr, true, dxu, dxv, dyu,
                 dyv);

    Desc dmbias = dmg;
    dmbias.flags = 2u | (8u << 8) | (15u << 23);  // +0.5
    writeDesc(0x900, dmbias);
    pulseInvalidate();
    runModelCase("TEX.GRAD positive bias", dmbias, false, true, 0xff, u, v,
                 false, nullptr, nullptr, true, dxu, dxv, dyu, dyv);

    Desc dmclamp = dmg;
    dmclamp.flags = 2u | (1u << 19) | (2u << 23);
    writeDesc(0x900, dmclamp);
    pulseInvalidate();
    runModelCase("TEX.GRAD min/max LOD clamp", dmclamp, false, true, 0xff, u,
                 v, false, nullptr, nullptr, true, dxu, dxv, dyu, dyv);
    writeDesc(0x900, dm);
    pulseInvalidate();
  }

  // Same ladder with a non-zero level stride (0x400 bytes apart).
  Desc dms = dm;
  dms.mipStride = 0x400;
  dms.base = 0x6000;
  for (uint32_t level = 0; level < 4; level++) {
    Level l = levelOf(dms, level);
    for (uint32_t y = 0; y < l.h; y++)
      for (uint32_t x = 0; x < l.w; x++)
        putTexel(l.base, l.pitch, x, y,
                 static_cast<uint8_t>(30 + level * 50 + x),
                 static_cast<uint8_t>(40 + level * 40 + y),
                 static_cast<uint8_t>(60 + level * 30), 255);
  }
  writeDesc(0x900, dms);
  pulseInvalidate();
  runModelCase("TXL strided mip ladder", dms, false, false, 0x3ff, u, v, true,
               lodBits);

  // Descriptor LOD bias: TEX with +1.0 bias and nearest filtering picks mip 1
  // without a TXL operand.  Zero bias is the unchanged increment-1 path.
  Desc dmb = dm;
  dmb.flags = (0x10u << 8) | (15u << 23);  // Q4.4 +1.0
  writeDesc(0x900, dmb);
  pulseInvalidate();
  runModelCase("TEX descriptor LOD bias", dmb, false, false, 0xf, u, v);
  dmb.flags = (0xf0u << 8) | (15u << 23);  // Q4.4 -1.0 clamps to mip 0
  writeDesc(0x900, dmb);
  pulseInvalidate();
  runModelCase("TEX negative LOD bias clamps", dmb, false, false, 0xf, u, v);

  // sRGB decode: nearest, bilinear (encoded-space filter, documented bound)
  // and TLD all return the canonical linear F32 table value.
  Desc ds = d;
  ds.format = 1;
  writeDesc(0x900, ds);
  pulseInvalidate();
  for (int l = 0; l < 4; l++) {
    float su = 0.1f + 0.2f * l, sv = 0.9f - 0.15f * l;
    std::memcpy(&u[l], &su, 4);
    std::memcpy(&v[l], &sv, 4);
  }
  runModelCase("sRGB nearest decode", ds, false, false, 0xf, u, v);
  Desc dsb = ds; dsb.filter = 1;
  writeDesc(0x900, dsb);
  pulseInvalidate();
  runModelCase("sRGB bilinear decode", dsb, false, true, 0xf, u, v);
  for (int l = 0; l < 4; l++) {
    int x = l, y = 3 - l;
    std::memcpy(&u[l], &x, 4);
    std::memcpy(&v[l], &y, 4);
  }
  writeDesc(0x900, ds);
  pulseInvalidate();
  runModelCase("sRGB TLD decode", ds, true, false, 0xf, u, v);

  // ------------------------------------------------------------------
  // G6.6d: MIRRORED_REPEAT, CLAMP_TO_BORDER, integer formats, BC1..BC5.
  // ------------------------------------------------------------------
  // MIRRORED_REPEAT: negative, fractional and periodic coordinates.
  float miu[8] = {-0.25f, 1.25f, -1.0f, 2.75f, -2.25f, 0.5f, 1.5f, -0.5f};
  for (int l = 0; l < 8; l++) {
    std::memcpy(&u[l], &miu[l], 4);
    float z = 0.25f * l;
    std::memcpy(&v[l], &z, 4);
  }
  Desc dmir = d;
  dmir.wrapU = 2;
  dmir.wrapV = 2;
  writeDesc(0x900, dmir);
  pulseInvalidate();
  runModelCase("mirrored repeat nearest", dmir, false, false, 0xff, u, v);
  Desc dmirb = dmir;
  dmirb.filter = 1;
  writeDesc(0x900, dmirb);
  pulseInvalidate();
  runModelCase("mirrored repeat bilinear", dmirb, false, true, 0xff, u, v);

  // MIRROR_CLAMP_TO_EDGE: clamp01(|x|) on both axes, nearest and bilinear.
  Desc dmc = d;
  dmc.wrapU = 4;
  dmc.wrapV = 4;
  writeDesc(0x900, dmc);
  pulseInvalidate();
  runModelCase("mirror clamp nearest", dmc, false, false, 0xff, u, v);
  Desc dmcb = dmc;
  dmcb.filter = 1;
  writeDesc(0x900, dmcb);
  pulseInvalidate();
  runModelCase("mirror clamp bilinear", dmcb, false, true, 0xff, u, v);

  // CLAMP_TO_BORDER: outside [0,1] returns the descriptor border colour.
  float bou[6] = {-0.1f, 1.1f, 0.5f, 2.0f, -2.0f, 0.999f};
  float bov[6] = {0.5f, 0.5f, -0.2f, 0.5f, 1.5f, 1.001f};
  for (int l = 0; l < 6; l++) {
    std::memcpy(&u[l], &bou[l], 4);
    std::memcpy(&v[l], &bov[l], 4);
  }
  for (uint32_t border = 0; border < 3; border++) {
    Desc dbo = d;
    dbo.wrapU = 3;
    dbo.wrapV = 3;
    dbo.flags = border << 2;
    writeDesc(0x900, dbo);
    pulseInvalidate();
    const char *names[3] = {"clamp to transparent border",
                            "clamp to opaque black border",
                            "clamp to opaque white border"};
    runModelCase(names[border], dbo, false, false, 0x3f, u, v);
  }

  // Integer formats: TLD/TEX return zero- or sign-extended channel words.
  for (uint32_t ifmt = 2; ifmt <= 3; ifmt++) {
    Desc di = d;
    di.format = ifmt;
    writeDesc(0x900, di);
    pulseInvalidate();
    for (int l = 0; l < 16; l++) {
      int x = l & 3, y = l >> 2;
      std::memcpy(&u[l], &x, 4);
      std::memcpy(&v[l], &y, 4);
    }
    runModelCase(ifmt == 2 ? "RGBA8_UINT TLD fetch (16 texels)"
                           : "RGBA8_SINT TLD fetch (16 texels)",
                 di, true, false, 0xffff, u, v);
    float ix = 0.3f, iy = 0.7f;
    std::memcpy(&u[0], &ix, 4);
    std::memcpy(&v[0], &iy, 4);
    runModelCase(ifmt == 2 ? "RGBA8_UINT nearest sample"
                           : "RGBA8_SINT nearest sample", di, false, false,
                 0x1, u, v);
    // Integer TLD out-of-range still faults with code 3.
    {
      int oobx = 4, ooby = 0;
      std::memcpy(&u[0], &oobx, 4);
      std::memcpy(&v[0], &ooby, 4);
      Sample ob = runTmu(true, 0x900, 0x1, u, v);
      check(ob.fault && ob.code == 3,
            ifmt == 2 ? "RGBA8_UINT TLD out-of-range faults code 3"
                      : "RGBA8_SINT TLD out-of-range faults code 3");
    }
    // Integer CLAMP_TO_BORDER returns integer 0/1 channels (never F32 bits).
    for (uint32_t border = 0; border < 3; border++) {
      Desc db = di;
      db.wrapU = 3;
      db.wrapV = 3;
      db.flags = border << 2;
      writeDesc(0x900, db);
      pulseInvalidate();
      char name[96];
      std::snprintf(name, sizeof name,
                    ifmt == 2 ? "RGBA8_UINT border %u"
                              : "RGBA8_SINT border %u",
                    border);
      float bu[8] = {-0.25f, 1.25f, 0.5f, 0.5f, 2.0f, -2.0f, 0.5f, 0.5f};
      float bv[8] = {0.5f, 0.5f, -0.25f, 1.25f, 0.5f, 0.5f, 2.0f, -2.0f};
      for (int l = 0; l < 8; l++) {
        std::memcpy(&u[l], &bu[l], 4);
        std::memcpy(&v[l], &bv[l], 4);
      }
      runModelCase(name, db, false, false, 0xff, u, v);
    }
  }

  // Multi-mip integer sampled images (RGBA8_UINT/SINT): nearest filtering
  // with nearest mipmapMode selects the nearest mip for implicit TEX.GRAD,
  // explicit TXL and TLD explicit Lod.  Distinct content per level makes a
  // wrong-mip selection visible.
  for (uint32_t ifmt = 2; ifmt <= 3; ifmt++) {
    Desc di;
    di.base = 0x30000;
    di.width = 4;
    di.height = 4;
    di.pitch = 16;
    di.format = ifmt;
    di.mipCount = 3;
    di.flags = 15u << 23;  // no maxLod clamp
    for (uint32_t mip = 0; mip < 3; mip++) {
      Level lv = levelOf(di, mip, 0);
      for (uint32_t y = 0; y < lv.h; y++)
        for (uint32_t x = 0; x < lv.w; x++)
          for (uint32_t c = 0; c < 4; c++)
            mem[lv.base + y * lv.pitch + x * 4 + c] =
                static_cast<uint8_t>((31 + ifmt * 17 + mip * 61 +
                                      x * 13 + y * 29 + c * 47) & 0xff);
    }
    writeDesc(0x900, di);
    pulseInvalidate();
    for (int l = 0; l < 8; l++) {
      float fu = 0.125f + 0.125f * l;
      float fv = 0.25f;
      std::memcpy(&u[l], &fu, 4);
      std::memcpy(&v[l], &fv, 4);
    }
    auto ifmt_tag = [&](const char *what) {
      static char names[8][96];
      static int idx = 0;
      char *nm = names[idx++ & 7];
      std::snprintf(nm, 96, "RGBA8_%s %s", ifmt == 2 ? "UINT" : "SINT",
                    what);
      return nm;
    };
    // Explicit TXL LOD 0/1/2 selects each mip level.
    {
      uint32_t lodb[4];
      float lods[4] = {0.0f, 1.0f, 2.0f, 0.49f};
      for (int l = 0; l < 4; l++) std::memcpy(&lodb[l], &lods[l], 4);
      runModelCase(ifmt_tag("TXL explicit mip 0/1/2"), di, false, false,
                   0xf, u, v, true, lodb);
    }
    // Implicit TEX.GRAD: 0.5 texel/px derivative at width 4 -> LOD 1,
    // 0.125 -> LOD 0, 1.0 -> LOD 2 (nearest mip, no trilinear blend).
    {
      uint32_t gdx[4] = {0, 0, 0, 0};
      float d0 = 0.125f, d1 = 0.5f, d2 = 1.0f;
      std::memcpy(&gdx[0], &d0, 4);
      std::memcpy(&gdx[1], &d1, 4);
      std::memcpy(&gdx[2], &d2, 4);
      uint32_t zero[4] = {0, 0, 0, 0};
      runModelCase(ifmt_tag("TEX.GRAD implicit nearest mip"), di, false,
                   false, 0x7, u, v, false, nullptr, nullptr, true, gdx,
                   zero, zero, zero);
    }
    // TLD explicit Lod 0/1/2 with per-level coordinate bounds.
    {
      uint32_t txy_u[4], txy_v[4], tl[4];
      int32_t xs[4] = {1, 1, 0, 0};
      int32_t ys[4] = {1, 1, 0, 0};
      int32_t ls[4] = {0, 1, 2, 0};
      for (int l = 0; l < 4; l++) {
        txy_u[l] = static_cast<uint32_t>(xs[l]);
        txy_v[l] = static_cast<uint32_t>(ys[l]);
        tl[l] = static_cast<uint32_t>(ls[l]);
      }
      runModelCase(ifmt_tag("TLD explicit Lod 0/1/2"), di, true, false,
                   0x7, txy_u, txy_v, false, nullptr, nullptr, false,
                   nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                   false, nullptr, nullptr, tl);
    }
    // Trilinear/mipmap-linear flag still rejects integer formats loudly.
    {
      Desc dtr = di;
      dtr.flags |= 2u;
      writeDesc(0x900, dtr);
      pulseInvalidate();
      Sample r = runTmu(false, 0x900, 0x1, u, v);
      check(r.fault && r.code == 1,
            ifmt == 2 ? "RGBA8_UINT trilinear flag faults"
                      : "RGBA8_SINT trilinear flag faults");
    }
  }
  // Restore the original descriptor for the following sections.
  writeDesc(0x900, d);
  pulseInvalidate();

  // BC1: an 8x8 image with four distinct blocks (four-colour, three-colour
  // and transparent-index cases).  pitch = 2 blocks * 8 bytes = 16.
  {
    Desc dbc;
    dbc.base = 0xA000;
    dbc.width = 8;
    dbc.height = 8;
    dbc.pitch = 16;
    dbc.format = 4;
    uint8_t blk[8];
    makeBc1Block(0xF800, 0x001F, 0xE4E4E4E4u, blk);  // red/blue, 4-colour
    putBlock(dbc.base, dbc.pitch, 0, 0, 8, blk);
    makeBc1Block(0x07E0, 0xFFFF, 0xFFFFFFFFu, blk);  // green/white, 3-colour
    putBlock(dbc.base, dbc.pitch, 1, 0, 8, blk);
    makeBc1Block(0x8410, 0x8410, 0x39393939u, blk);  // equal endpoints
    putBlock(dbc.base, dbc.pitch, 0, 1, 8, blk);
    makeBc1Block(0x0000, 0xFFFF, 0x1B1B1B1Bu, blk);
    putBlock(dbc.base, dbc.pitch, 1, 1, 8, blk);
    writeDesc(0x900, dbc);
    pulseInvalidate();
    float cu[8] = {0.0f, 0.125f, 0.25f, 0.4f, 0.6f, 0.875f, 0.999f, 0.5f};
    float cv[8] = {0.0f, 0.125f, 0.5f, 0.4f, 0.6f, 0.875f, 0.999f, 0.75f};
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &cu[l], 4);
      std::memcpy(&v[l], &cv[l], 4);
    }
    runModelCase("BC1 nearest decode", dbc, false, false, 0xff, u, v);
    Desc dbcb = dbc;
    dbcb.filter = 1;
    writeDesc(0x900, dbcb);
    pulseInvalidate();
    runModelCase("BC1 bilinear decode", dbcb, false, true, 0xff, u, v);
    for (int l = 0; l < 6; l++) {
      int x = (l == 4) ? 1 : (l == 5 ? 2 : l * 2);
      int y = (l == 4 || l == 5) ? 4 : ((l * 3) & 7);
      std::memcpy(&u[l], &x, 4);
      std::memcpy(&v[l], &y, 4);
    }
    writeDesc(0x900, dbc);
    pulseInvalidate();
    runModelCase("BC1 TLD fetch", dbc, true, false, 0x3f, u, v);

    // Mip 1 of the BC1 ladder is one 4x4 block at base + 32 bytes.
    Desc dbcm = dbc;
    dbcm.mipCount = 2;
    makeBc1Block(0x07FF, 0xF800, 0xE4E4E4E4u, blk);
    putBlock(dbc.base + 32, 8, 0, 0, 8, blk);
    writeDesc(0x900, dbcm);
    pulseInvalidate();
    uint32_t lod1[32]{};
    float one = 1.0f;
    std::memcpy(&lod1[0], &one, 4);
    runModelCase("BC1 mip 1 selection", dbcm, false, false, 0x1, u, v, true,
                 lod1);
  }

  // BC3 / BC2 / BC4 / BC5: 8x8 images of 16- or 8-byte blocks.
  {
    uint8_t blk[16];
    // BC3: alpha endpoints 200/50 (8-value mode), colour red/blue 4-colour.
    for (int i = 0; i < 8; i++) blk[i] = 0;
    blk[0] = 200; blk[1] = 50;
    uint64_t aidx = 0;
    for (int t = 0; t < 16; t++) aidx |= static_cast<uint64_t>(t & 7) << (3 * t);
    for (int i = 0; i < 6; i++) blk[2 + i] = (aidx >> (8 * i)) & 0xff;
    makeBc1Block(0xF800, 0x001F, 0xE4E4E4E4u, blk + 8);  // 4-colour forced
    Desc dbc3;
    dbc3.base = 0xB000; dbc3.width = 8; dbc3.height = 8; dbc3.pitch = 32;
    dbc3.format = 8;
    putBlock(dbc3.base, dbc3.pitch, 0, 0, 16, blk);
    makeBc1Block(0x07E0, 0x001F, 0x1B1B1B1Bu, blk + 8);
    putBlock(dbc3.base, dbc3.pitch, 1, 0, 16, blk);
    makeBc1Block(0x001F, 0x07E0, 0x39393939u, blk + 8);
    putBlock(dbc3.base, dbc3.pitch, 0, 1, 16, blk);
    makeBc1Block(0xFFFF, 0x0000, 0xE4E4E4E4u, blk + 8);
    putBlock(dbc3.base, dbc3.pitch, 1, 1, 16, blk);
    writeDesc(0x900, dbc3);
    pulseInvalidate();
    float c3u[8] = {0.0f, 0.3f, 0.5f, 0.7f, 0.9f, 0.999f, 0.2f, 0.8f};
    float c3v[8] = {0.0f, 0.4f, 0.6f, 0.9f, 0.1f, 0.3f, 0.7f, 0.5f};
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &c3u[l], 4);
      std::memcpy(&v[l], &c3v[l], 4);
    }
    runModelCase("BC3 nearest decode", dbc3, false, false, 0xff, u, v);
    Desc dbc3b = dbc3;
    dbc3b.filter = 1;
    writeDesc(0x900, dbc3b);
    pulseInvalidate();
    runModelCase("BC3 bilinear decode", dbc3b, false, true, 0xff, u, v);

    // BC2: explicit 4-bit alpha + four 565 colours.
    for (int i = 0; i < 8; i++) blk[i] = static_cast<uint8_t>(0x10 * i);
    blk[0] = 0x21; blk[1] = 0x43; blk[2] = 0x65; blk[3] = 0x87;
    blk[4] = 0xA9; blk[5] = 0xCB; blk[6] = 0xED; blk[7] = 0x0F;
    blk[8] = 0xFF; blk[9] = 0x07; blk[10] = 0x1F; blk[11] = 0x00;
    blk[12] = 0xE0; blk[13] = 0xF8; blk[14] = 0x1B; blk[15] = 0x1B;
    Desc dbc2;
    dbc2.base = 0xC000; dbc2.width = 8; dbc2.height = 8; dbc2.pitch = 32;
    dbc2.format = 6;
    for (uint32_t by = 0; by < 2; by++)
      for (uint32_t bx = 0; bx < 2; bx++) {
        blk[0] = static_cast<uint8_t>(0x11 * (bx + 2 * by + 1));
        putBlock(dbc2.base, dbc2.pitch, bx, by, 16, blk);
      }
    writeDesc(0x900, dbc2);
    pulseInvalidate();
    runModelCase("BC2 nearest decode", dbc2, false, false, 0xff, u, v);

    // BC4: one alpha block per texel block (R only).
    uint8_t ab[8];
    ab[0] = 240; ab[1] = 10;
    uint64_t bidx = 0;
    for (int t = 0; t < 16; t++) bidx |= static_cast<uint64_t>(t & 7) << (3 * t);
    for (int i = 0; i < 6; i++) ab[2 + i] = (bidx >> (8 * i)) & 0xff;
    Desc dbc4;
    dbc4.base = 0xD000; dbc4.width = 8; dbc4.height = 8; dbc4.pitch = 16;
    dbc4.format = 10;
    for (uint32_t by = 0; by < 2; by++)
      for (uint32_t bx = 0; bx < 2; bx++)
        putBlock(dbc4.base, dbc4.pitch, bx, by, 8, ab);
    writeDesc(0x900, dbc4);
    pulseInvalidate();
    runModelCase("BC4 nearest decode", dbc4, false, false, 0xff, u, v);

    // BC5: two alpha blocks (R and G).
    uint8_t rg[16];
    for (int i = 0; i < 8; i++) rg[i] = ab[i];
    ab[0] = 30; ab[1] = 220;
    for (int i = 0; i < 8; i++) rg[8 + i] = ab[i];
    Desc dbc5;
    dbc5.base = 0xE000; dbc5.width = 8; dbc5.height = 8; dbc5.pitch = 32;
    dbc5.format = 11;
    for (uint32_t by = 0; by < 2; by++)
      for (uint32_t bx = 0; bx < 2; bx++)
        putBlock(dbc5.base, dbc5.pitch, bx, by, 16, rg);
    writeDesc(0x900, dbc5);
    pulseInvalidate();
    runModelCase("BC5 nearest decode", dbc5, false, false, 0xff, u, v);
  }
  // G6.6h: ASTC LDR 4x4/6x6/8x8 decode (void-extent, single/two partition,
  // dual-plane, all weight ranges, CEM LDR modes, sRGB, negative faults).
  {
    auto hexblk = [](const char *hex, uint8_t out[16]) {
      auto nib = [](char c) {
        return static_cast<uint8_t>(
            c >= '0' && c <= '9' ? c - '0'
            : c >= 'a' && c <= 'f' ? c - 'a' + 10
                                   : c - 'A' + 10);
      };
      for (int i = 0; i < 16; i++)
        out[i] = static_cast<uint8_t>((nib(hex[2 * i]) << 4) |
                                      nib(hex[2 * i + 1]));
    };
    uint64_t astcBase = 0x30000;
    for (const AstcTestBlock &tb : kAstcTestBlocks) {
      uint8_t blk[16];
      hexblk(tb.hex, blk);
      const bool hdr_block = std::strncmp(tb.name, "hdr_", 4) == 0;
      Desc da;
      da.base = astcBase;
      da.width = tb.bw; da.height = tb.bh;
      da.pitch = 16; da.format = tb.fmt;
      if (hdr_block) da.flags = 1u << 31;
      putBlock(da.base, da.pitch, 0, 0, 16, blk);
      writeDesc(0x900, da);
      pulseInvalidate();
      astcBase += 0x100;
      if (tb.negative) {
        for (int l = 0; l < 4; l++) {
          std::memcpy(&u[l], &l, 4);
          std::memcpy(&v[l], &l, 4);
        }
        Sample bad = runTmu(true, 0x900, 0x1, u, v);
        char name[128];
        std::snprintf(name, sizeof name, "ASTC negative %s faults", tb.name);
        check(bad.fault && bad.code == 1, name);
        continue;
      }
      // Every positive block: TLD fetch a spread of footprint texels.
      uint32_t mask = 0;
      int count = static_cast<int>(tb.bw * tb.bh);
      for (int l = 0; l < 32; l++) {
        int idx = (count <= 32) ? l : ((l * 2 + (l >> 2)) % count);
        if (l >= count && count <= 32) break;
        int x = idx % tb.bw, y = idx / tb.bw;
        std::memcpy(&u[l], &x, 4);
        std::memcpy(&v[l], &y, 4);
        mask |= 1u << l;
      }
      char name[128];
      std::snprintf(name, sizeof name, "ASTC TLD %s", tb.name);
      runModelCase(name, da, true, false, mask, u, v);
      // Nearest/bilinear sampling at a few normalized coordinates.
      float fu[8] = {0.0f, 0.13f, 0.31f, 0.5f, 0.69f, 0.87f, 0.999f, 1.0f};
      float fv[8] = {0.0f, 0.77f, 0.22f, 0.5f, 0.33f, 0.91f, 0.001f, 1.0f};
      for (int l = 0; l < 8; l++) {
        std::memcpy(&u[l], &fu[l], 4);
        std::memcpy(&v[l], &fv[l], 4);
      }
      std::snprintf(name, sizeof name, "ASTC nearest %s", tb.name);
      runModelCase(name, da, false, false, 0xff, u, v);
      Desc dab = da;
      dab.filter = 1;
      writeDesc(0x900, dab);
      pulseInvalidate();
      std::snprintf(name, sizeof name, "ASTC bilinear %s", tb.name);
      runModelCase(name, dab, false, true, 0xff, u, v);
    }
    // G6.6r.3 random differential: the shared fixed corpus exercises the
    // C++ exact model and the Scala-generated AstcDecode RTL bit-for-bit,
    // including four-partition structured blocks and illegal/edge encodings.
    {
      int random_bad = 0;
      int random_valid = 0;
      int random_reject = 0;
      uint32_t idx = 0;
      for (const AstcRandomBlock &rb : kAstcRandomBlocks) {
        uint8_t blk[16];
        hexblk(rb.hex, blk);
        uint32_t bw = 4, bh = 4;
        aurora::tex::astc_block_dims(rb.fmt, &bw, &bh);
        Desc dr;
        dr.base = 0x38000 + (idx & 0xFu) * 0x40u;
        dr.width = bw; dr.height = bh; dr.pitch = 16; dr.format = rb.fmt;
        dr.flags = rb.hdr ? (1u << 31) : 0u;
        putBlock(dr.base, dr.pitch, 0, 0, 16, blk);
        writeDesc(0x900, dr);
        pulseInvalidate();
        uint32_t ru[32]{}, rv[32]{};
        for (int l = 0; l < 32; l++) {
          uint32_t x = static_cast<uint32_t>(l) % bw;
          uint32_t y = (static_cast<uint32_t>(l) / bw) % bh;
          std::memcpy(&ru[l], &x, 4);
          std::memcpy(&rv[l], &y, 4);
        }
        aurora::tex::Rgba8 probe{};
        const bool valid = aurora::tex::decode_astc(
            rb.fmt, blk, 0, 0, &probe, rb.hdr != 0);
        Sample got = runTmu(true, 0x900, 0xffffffffu, ru, rv, 200000);
        if (!valid) {
          random_reject++;
          if (!got.fault || got.code != 1) {
            if (random_bad < 4)
              std::printf("FAIL ASTC random reject #%u fmt=%u hdr=%u "
                          "fault=%d code=%u\n",
                          idx, rb.fmt, rb.hdr, got.fault ? 1 : 0, got.code);
            random_bad++;
          }
        } else {
          random_valid++;
          bool lane_ok = !got.fault;
          for (int l = 0; l < 32 && lane_ok; l++) {
            auto want = modelSample(dr, 3, false, ru[l], rv[l]);
            lane_ok = got.r[l] == want[0] && got.g[l] == want[1] &&
                      got.b[l] == want[2] && got.a[l] == want[3];
          }
          if (!lane_ok) {
            if (random_bad < 4)
              std::printf("FAIL ASTC random decode #%u fmt=%u hdr=%u "
                          "fault=%d code=%u\n",
                          idx, rb.fmt, rb.hdr, got.fault ? 1 : 0, got.code);
            random_bad++;
          }
        }
        idx++;
      }
      char rname[160];
      std::snprintf(rname, sizeof rname,
                    "ASTC random corpus %d blocks (%d valid / %d rejected)",
                    static_cast<int>(idx), random_valid, random_reject);
      check(random_bad == 0, rname);
    }
    // ASTC mip ladder: 8x8 format16 (4 blocks, pitch 32) then a 4x4 block at
    // base + 64; mip 1 selection via explicit LOD.
    Desc dam;
    dam.base = astcBase; dam.width = 8; dam.height = 8; dam.pitch = 32;
    dam.format = 16; dam.mipCount = 2;
    uint8_t blk0[16];
    for (const AstcTestBlock &tb : kAstcTestBlocks)
      if (std::strcmp(tb.name, "cem8_mixed_4x4") == 0) hexblk(tb.hex, blk0);
    for (uint32_t by = 0; by < 2; by++)
      for (uint32_t bx = 0; bx < 2; bx++)
        putBlock(dam.base, dam.pitch, bx, by, 16, blk0);
    for (const AstcTestBlock &tb : kAstcTestBlocks)
      if (std::strcmp(tb.name, "cem8_zero_4x4") == 0) hexblk(tb.hex, blk0);
    putBlock(dam.base + 64, 16, 0, 0, 16, blk0);
    writeDesc(0x900, dam);
    pulseInvalidate();
    for (int l = 0; l < 8; l++) {
      float fu = 0.1f + 0.1f * l, fv = 0.9f - 0.1f * l;
      std::memcpy(&u[l], &fu, 4);
      std::memcpy(&v[l], &fv, 4);
    }
    uint32_t lod1[32]{};
    float one = 1.0f;
    for (int l = 0; l < 32; l++) std::memcpy(&lod1[l], &one, 4);
    runModelCase("ASTC mip 1 selection", dam, false, false, 0xff, u, v,
                 true, lod1);
    // ASTC descriptor legality: 16-byte block alignment and format range.
    {
      uint8_t vb[16];
      hexblk("fcfdffffffffffff34127856bc9af0de", vb);
      Desc dbad;
      dbad.base = astcBase; dbad.width = 4; dbad.height = 4;
      dbad.pitch = 20; dbad.format = 16;
      putBlock(dbad.base, 32, 0, 0, 16, vb);
      writeDesc(0x900, dbad);
      pulseInvalidate();
      for (int l = 0; l < 4; l++) {
        std::memcpy(&u[l], &l, 4);
        std::memcpy(&v[l], &l, 4);
      }
      Sample badalign = runTmu(true, 0x900, 0x1, u, v);
      check(badalign.fault && badalign.code == 1,
            "ASTC unaligned descriptor pitch faults code 1");
      Desc dfmt;
      dfmt.base = astcBase; dfmt.width = 4; dfmt.height = 4;
      dfmt.pitch = 16; dfmt.format = 60;
      putBlock(dfmt.base, dfmt.pitch, 0, 0, 16, vb);
      writeDesc(0x900, dfmt);
      pulseInvalidate();
      Sample badfmt = runTmu(true, 0x900, 0x1, u, v);
      check(badfmt.fault && badfmt.code == 1,
            "ASTC reserved footprint 60 faults code 1");
      Desc dhdr_odd = dfmt;
      dhdr_odd.format = 17;
      dhdr_odd.flags = 1u << 31;
      writeDesc(0x900, dhdr_odd);
      pulseInvalidate();
      Sample rhodd = runTmu(true, 0x900, 0x1, u, v);
      check(rhodd.fault && rhodd.code == 1,
            "ASTC HDR profile on sRGB/odd footprint faults code 1");
      Desc dhdr_bc = dfmt;
      dhdr_bc.format = 4;
      dhdr_bc.flags = 1u << 31;
      writeDesc(0x900, dhdr_bc);
      pulseInvalidate();
      Sample rhbc = runTmu(true, 0x900, 0x1, u, v);
      check(rhbc.fault && rhbc.code == 1,
            "ASTC HDR profile on non-ASTC format faults code 1");
      Desc dhdr_srgbflag = dfmt;
      dhdr_srgbflag.format = 16;
      dhdr_srgbflag.flags = (1u << 31) | 1u;
      writeDesc(0x900, dhdr_srgbflag);
      pulseInvalidate();
      Sample rhsf = runTmu(true, 0x900, 0x1, u, v);
      check(rhsf.fault && rhsf.code == 1,
            "ASTC HDR profile with sRGB flag faults code 1");
    }
    // G6.6r.6 bounded ASTC HDR RGBA16F readback/sampling breadth: additive
    // internal formats 64..77 over all 14 standard 2D footprints, nearest
    // TEX/TLD with exact binary16->binary32 output and loud validation.
    {
      uint64_t hfBase = 0x50000;
      for (const AstcTestBlock &tb : kAstcTestBlocks) {
        if (tb.fmt < 16 || tb.fmt > 43) continue;
        uint8_t blk[16];
        hexblk(tb.hex, blk);
        const uint32_t addfmt = hdr_f16_format(tb.fmt);
        Desc dh;
        dh.base = hfBase; dh.width = tb.bw; dh.height = tb.bh;
        dh.pitch = 16; dh.format = addfmt;
        putBlock(dh.base, dh.pitch, 0, 0, 16, blk);
        writeDesc(0x900, dh);
        pulseInvalidate();
        hfBase += 0x100;
        aurora::tex::AstcF16 probe{};
        const bool ok = aurora::tex::decode_astc_hdr_f16(
            addfmt, blk, 0, 0, &probe);
        if (!ok) {
          for (int l = 0; l < 4; l++) {
            std::memcpy(&u[l], &l, 4);
            std::memcpy(&v[l], &l, 4);
          }
          Sample bad = runTmu(true, 0x900, 0x1, u, v);
          char name[160];
          std::snprintf(name, sizeof name,
                        "ASTC HDR RGBA16F negative %s faults", tb.name);
          check(bad.fault && bad.code == 1, name);
          continue;
        }
        uint32_t mask = 0;
        int count = static_cast<int>(tb.bw * tb.bh);
        for (int l = 0; l < 32; l++) {
          int idx = (count <= 32) ? l : ((l * 2 + (l >> 2)) % count);
          if (l >= count && count <= 32) break;
          int x = idx % tb.bw, y = idx / tb.bw;
          std::memcpy(&u[l], &x, 4);
          std::memcpy(&v[l], &y, 4);
          mask |= 1u << l;
        }
        char name[160];
        std::snprintf(name, sizeof name,
                      "ASTC HDR RGBA16F TLD %s", tb.name);
        runModelCase(name, dh, true, false, mask, u, v);
        float fu[4] = {0.0f, 0.13f, 0.69f, 0.999f};
        float fv[4] = {0.0f, 0.77f, 0.33f, 0.001f};
        for (int l = 0; l < 4; l++) {
          std::memcpy(&u[l], &fu[l], 4);
          std::memcpy(&v[l], &fv[l], 4);
        }
        std::snprintf(name, sizeof name,
                      "ASTC HDR RGBA16F TEX %s", tb.name);
        runModelCase(name, dh, false, false, 0xf, u, v);
        // Batch 14 X1: implicit fragment sampling lowers to TEX.GRAD; with one
        // nearest mip this is exactly the single-texel HDR sample.
        uint32_t hdxu[32]{}, hdxv[32]{}, hdyu[32]{}, hdyv[32]{};
        for (int l = 0; l < 4; l++) {
          hdxu[l] = f2b(0.0125f);
          hdxv[l] = f2b(0.00390625f);
          hdyu[l] = f2b(-0.00390625f);
          hdyv[l] = f2b(0.025f);
        }
        std::snprintf(name, sizeof name,
                      "ASTC HDR RGBA16F TEX.GRAD nearest %s", tb.name);
        runModelCase(name, dh, false, false, 0xf, u, v, false, nullptr,
                     nullptr, true, hdxu, hdxv, hdyu, hdyv);
      }
      // Random standard-footprint HDR RGBA16F corpus (C++ model vs RTL).
      {
        int random_bad = 0, random_valid = 0, random_reject = 0;
        uint32_t idx = 0;
        for (const AstcRandomBlock &rb : kAstcRandomBlocks) {
          if (rb.fmt < 16 || rb.fmt > 43) continue;
          uint8_t blk[16];
          hexblk(rb.hex, blk);
          const uint32_t addfmt = hdr_f16_format(rb.fmt);
          uint32_t bw = 4, bh = 4;
          aurora::tex::astc_block_dims(addfmt, &bw, &bh);
          Desc dr;
          dr.base = 0x68000 + (idx & 0xfu) * 0x40u;
          dr.width = bw; dr.height = bh; dr.pitch = 16;
          dr.format = addfmt;
          putBlock(dr.base, dr.pitch, 0, 0, 16, blk);
          writeDesc(0x900, dr);
          pulseInvalidate();
          uint32_t ru[32]{}, rv[32]{};
          for (int l = 0; l < 32; l++) {
            uint32_t x = static_cast<uint32_t>(l) % bw;
            uint32_t y = (static_cast<uint32_t>(l) / bw) % bh;
            std::memcpy(&ru[l], &x, 4);
            std::memcpy(&rv[l], &y, 4);
          }
          aurora::tex::AstcF16 probe{};
          const bool valid = aurora::tex::decode_astc_hdr_f16(
              addfmt, blk, 0, 0, &probe);
          Sample got = runTmu(true, 0x900, 0xffffffffu, ru, rv, 200000);
          if (!valid) {
            random_reject++;
            if (!got.fault || got.code != 1) {
              if (random_bad < 4)
                std::printf("FAIL ASTC HDR RGBA16F random reject #%u "
                            "fmt=%u fault=%d code=%u\n",
                            idx, addfmt, got.fault ? 1 : 0, got.code);
              random_bad++;
            }
          } else {
            random_valid++;
            bool lane_ok = !got.fault;
            for (int l = 0; l < 32 && lane_ok; l++) {
              auto want = modelSample(dr, 3, false, ru[l], rv[l]);
              lane_ok = got.r[l] == want[0] && got.g[l] == want[1] &&
                        got.b[l] == want[2] && got.a[l] == want[3];
            }
            if (!lane_ok) {
              if (random_bad < 4)
                std::printf("FAIL ASTC HDR RGBA16F random decode #%u "
                            "fmt=%u fault=%d code=%u\n",
                            idx, addfmt, got.fault ? 1 : 0, got.code);
              random_bad++;
            }
          }
          idx++;
        }
        char rname[200];
        std::snprintf(rname, sizeof rname,
                      "ASTC HDR RGBA16F random corpus %d blocks "
                      "(%d valid / %d rejected)",
                      static_cast<int>(idx), random_valid, random_reject);
        check(random_bad == 0, rname);
      }
      // Descriptor/format/flag negative matrix (all fault code 1).
      {
        uint8_t hblk[16];
        hexblk("53e03e9af9ad02fb5e381fcdfc56817d", hblk);
        Desc base;
        base.base = 0x70000; base.width = 4; base.height = 4;
        base.pitch = 16; base.format = 64;
        putBlock(base.base, base.pitch, 0, 0, 16, hblk);
        struct F16Neg { const char *what; Desc d; };
        std::vector<F16Neg> negs;
        auto addneg = [&](const char *what, Desc d) {
          negs.push_back({what, d});
        };
        Desc t;
        t = base; t.format = 60;
        addneg("ASTC HDR RGBA16F reserved format 60 faults code 1", t);
        t = base; t.format = 63;
        addneg("ASTC HDR RGBA16F reserved format 63 faults code 1", t);
        t = base; t.format = 78;
        addneg("ASTC HDR RGBA16F format 78 faults code 1", t);
        t = base; t.flags = 1u << 31;
        addneg("ASTC HDR RGBA16F bit31 profile flag faults code 1", t);
        t = base; t.flags = 1u << 0;
        addneg("ASTC HDR RGBA16F sRGB flag faults code 1", t);
        t = base; t.flags = 1u << 1;
        addneg("ASTC HDR RGBA16F trilinear flag faults code 1", t);
        t = base; t.filter = 1;
        addneg("ASTC HDR RGBA16F linear filter faults code 1", t);
        t = base; t.mipCount = 2;
        addneg("ASTC HDR RGBA16F multi-mip faults code 1", t);
        t = base; t.flags = 1u << 7; t.layerCount = 1;
        addneg("ASTC HDR RGBA16F arrayed faults code 1", t);
        t = base; t.flags = 1u << 27; t.layerCount = 6;
        addneg("ASTC HDR RGBA16F cube faults code 1", t);
        t = base; t.flags = 1u << 28; t.layerCount = 1;
        addneg("ASTC HDR RGBA16F volume faults code 1", t);
        t = base; t.flags = 1u << 4;
        addneg("ASTC HDR RGBA16F anisotropy faults code 1", t);
        for (const F16Neg &ng : negs) {
          writeDesc(0x900, ng.d);
          pulseInvalidate();
          for (int l = 0; l < 4; l++) {
            std::memcpy(&u[l], &l, 4);
            std::memcpy(&v[l], &l, 4);
          }
          Sample r = runTmu(true, 0x900, 0x1, u, v);
          check(r.fault && r.code == 1, ng.what);
        }
        // Dual-plane block under a valid HDR RGBA16F descriptor faults.
        uint8_t dblk[16];
        hexblk("418491293ca451b865cc01c0cc33cc33", dblk);
        Desc dd = base;
        putBlock(dd.base, dd.pitch, 0, 0, 16, dblk);
        writeDesc(0x900, dd);
        pulseInvalidate();
        Sample rd = runTmu(true, 0x900, 0x1, u, v);
        check(rd.fault && rd.code == 1,
              "ASTC HDR RGBA16F dual-plane block faults code 1");
      }
    }
  }
  writeDesc(0x900, d);
  pulseInvalidate();

  // ------------------------------------------------------------------
  // G6.6e: depth-compare sampling (R8/R16/D16/D32).
  // ------------------------------------------------------------------
  const char *cmp_names[8] = {"never", "less", "equal", "lequal",
                              "greater", "notequal", "gequal", "always"};
  {
    // 4x4 depth images with distinct raw values.
    Desc dr8; dr8.base = 0x10000; dr8.width = 4; dr8.height = 4;
    dr8.pitch = 4; dr8.format = 12;
    Desc dr16 = dr8; dr16.base = 0x10800; dr16.pitch = 8; dr16.format = 13;
    Desc dd16 = dr8; dd16.base = 0x11000; dd16.pitch = 8; dd16.format = 14;
    Desc dd32 = dr8; dd32.base = 0x11800; dd32.pitch = 16; dd32.format = 15;
    for (uint32_t y = 0; y < 4; y++) {
      for (uint32_t x = 0; x < 4; x++) {
        mem[dr8.base + y * dr8.pitch + x] =
            static_cast<uint8_t>(10 + x * 40 + y * 80);
        const uint16_t v16 = static_cast<uint16_t>(1000 + x * 4000 + y * 8000);
        mem[dr16.base + y * dr16.pitch + 2 * x] = v16 & 0xff;
        mem[dr16.base + y * dr16.pitch + 2 * x + 1] = v16 >> 8;
        mem[dd16.base + y * dd16.pitch + 2 * x] = v16 & 0xff;
        mem[dd16.base + y * dd16.pitch + 2 * x + 1] = v16 >> 8;
        const float depth = 0.05f + 0.10f * static_cast<float>(x) +
                            0.20f * static_cast<float>(y);
        put32(dd32.base + y * dd32.pitch + 4 * x, f2b(depth));
      }
    }
    // One NaN texel and a NaN reference exercise the unordered contract.
    put32(dd32.base + 3 * dd32.pitch + 4 * 3, 0x7fc00000u);

    float cu[8] = {0.05f, 0.2f, 0.35f, 0.5f, 0.65f, 0.8f, 0.95f, 0.99f};
    float cv[8] = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f, 0.2f, 0.6f, 0.4f};
    float cr[8] = {0.0f, 0.05f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f, 0.333f};
    uint32_t refs[32]{};
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &cu[l], 4);
      std::memcpy(&v[l], &cv[l], 4);
      std::memcpy(&refs[l], &cr[l], 4);
    }
    refs[6] = 0x7fc00000u;  // NaN reference lane

    struct FmtCase { Desc d; const char *name; };
    FmtCase fmts[4] = {{dr8, "R8_UNORM"}, {dr16, "R16_UNORM"},
                       {dd16, "D16_UNORM"}, {dd32, "D32_SFLOAT"}};
    for (const FmtCase &f : fmts) {
      for (uint32_t op = 0; op < 8; op++) {
        Desc dc = f.d;
        dc.flags = (1u << 6) | (op << 16);
        writeDesc(0x900, dc);
        pulseInvalidate();
        char name[128];
        std::snprintf(name, sizeof name, "%s compare %s nearest",
                      f.name, cmp_names[op]);
        runModelCase(name, dc, false, false, 0x7f, u, v, false, nullptr,
                     refs);
      }
    }
    for (const FmtCase &f : fmts) {
      Desc dc = f.d;
      for (uint32_t op = 1; op <= 6; op++) {
        dc.flags = (1u << 6) | (op << 16);
        dc.filter = 1;
        writeDesc(0x900, dc);
        pulseInvalidate();
        char name[128];
        std::snprintf(name, sizeof name, "%s compare %s linear",
                      f.name, cmp_names[op]);
        runModelCase(name, dc, false, true, 0x7f, u, v, false, nullptr,
                     refs);
      }
    }
    // TEX.GRAD keeps the compare/2x2-PCF path unchanged at 1 tap (anisotropy
    // off): implicit LOD with a compare reference in ra+6.
    {
      Desc dc = dd16;
      dc.flags = (1u << 6) | (3u << 16);  // LEQUAL
      writeDesc(0x900, dc);
      pulseInvalidate();
      uint32_t gdxu[32]{}, gdxv[32]{}, gdyu[32]{}, gdyv[32]{};
      for (int l = 0; l < 8; l++) {
        float m = 0.03125f;
        std::memcpy(&gdxu[l], &m, 4);
        std::memcpy(&gdyv[l], &m, 4);
      }
      runModelCase("TEX.GRAD compare nearest implicit LOD", dc, false,
                   false, 0x7f, u, v, false, nullptr, refs, true,
                   gdxu, gdxv, gdyu, gdyv);
      Desc dcl = dc;
      dcl.filter = 1;
      writeDesc(0x900, dcl);
      pulseInvalidate();
      runModelCase("TEX.GRAD compare linear implicit LOD", dcl, false,
                   true, 0x7f, u, v, false, nullptr, refs, true,
                   gdxu, gdxv, gdyu, gdyv);
    }

    // Compare TXL: explicit F32 Lod in ra+2, compare reference in ra+3.
    // Covers R8/R16/D16/D32 nearest + 2x2 linear PCF, all eight compare ops,
    // packed mip selection (nearest + trilinear), clamped/negative/NaN/inf
    // Lod, border depth, 2D arrays and 3D volumes.
    {
      auto putDepthRaw = [&](uint64_t addr, uint32_t fmt, uint32_t raw) {
        if (fmt == 12) {
          mem[addr] = static_cast<uint8_t>(raw & 0xffu);
        } else if (fmt == 13 || fmt == 14) {
          mem[addr] = static_cast<uint8_t>(raw & 0xffu);
          mem[addr + 1] = static_cast<uint8_t>((raw >> 8) & 0xffu);
        } else {
          put32(addr, raw);
        }
      };
      struct TxlFmt { uint32_t fmt; uint64_t base; const char *name; };
      TxlFmt tfmts[4] = {{12, 0xc0000, "R8_UNORM"},
                         {13, 0xc1000, "R16_UNORM"},
                         {14, 0xc2000, "D16_UNORM"},
                         {15, 0xc3000, "D32_SFLOAT"}};
      // 4x4 + 2x2 + 1x1 packed mip ladder per format.
      for (const TxlFmt &tf : tfmts) {
        Desc d;
        d.base = tf.base; d.width = 4; d.height = 4;
        d.pitch = 4u * (tf.fmt == 12 ? 1u : tf.fmt == 15 ? 4u : 2u);
        d.format = tf.fmt; d.mipCount = 3; d.layerCount = 0;
        for (uint32_t m = 0; m < 3; m++) {
          Level l = levelOf(d, m, 0);
          for (uint32_t y = 0; y < l.h; y++)
            for (uint32_t x = 0; x < l.w; x++) {
              uint32_t raw;
              if (tf.fmt == 12) {
                raw = (23u + m * 71u + x * 43u + y * 37u) & 0xffu;
              } else if (tf.fmt == 13 || tf.fmt == 14) {
                raw = (1200u + m * 17000u + x * 9000u + y * 6000u) & 0xffffu;
              } else {
                raw = f2b(0.03f + 0.21f * static_cast<float>(m) +
                          0.11f * static_cast<float>(x) +
                          0.17f * static_cast<float>(y));
              }
              putDepthRaw(l.base + y * l.pitch +
                              x * (tf.fmt == 12 ? 1u :
                                   tf.fmt == 15 ? 4u : 2u),
                          tf.fmt, raw);
            }
        }
        uint32_t tu[32]{}, tv[32]{}, tlod[32]{}, tref[32]{};
        const float fu[7] = {0.05f, 0.2f, 0.35f, 0.5f, 0.65f, 0.8f, 0.95f};
        const float fv[7] = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f, 0.2f, 0.6f};
        const float fl[7] = {0.0f, 0.5f, 1.0f, 1.49f, 2.0f, -3.0f, 40.0f};
        const float fr[7] = {0.0f, 0.15f, 0.3f, 0.45f, 0.6f, 0.75f, 0.333f};
        for (int l = 0; l < 7; l++) {
          std::memcpy(&tu[l], &fu[l], 4);
          std::memcpy(&tv[l], &fv[l], 4);
          std::memcpy(&tlod[l], &fl[l], 4);
          std::memcpy(&tref[l], &fr[l], 4);
        }
        if (tf.fmt == 15) tref[6] = 0x7fc00000u;  // NaN reference lane
        Desc dtxl = d;
        dtxl.flags = (1u << 6) | (3u << 16) | (15u << 23);  // LEQUAL
        writeDesc(0x900, dtxl);
        pulseInvalidate();
        char nm[128];
        std::snprintf(nm, sizeof nm, "%s compare TXL nearest", tf.name);
        runModelCase(nm, dtxl, false, false, 0x7f, tu, tv, true, tlod,
                     tref);
        Desc dtxll = dtxl;
        dtxll.filter = 1;
        writeDesc(0x900, dtxll);
        pulseInvalidate();
        std::snprintf(nm, sizeof nm, "%s compare TXL linear PCF", tf.name);
        runModelCase(nm, dtxll, false, true, 0x7f, tu, tv, true, tlod,
                     tref);
        // Trilinear mip blending with explicit Lod (including negative/NaN
        // clamping below) on each format.
        Desc dtxlt = dtxll;
        dtxlt.flags |= 2u;  // mipmap linear
        writeDesc(0x900, dtxlt);
        pulseInvalidate();
        std::snprintf(nm, sizeof nm, "%s compare TXL trilinear", tf.name);
        runModelCase(nm, dtxlt, false, true, 0x7f, tu, tv, true, tlod,
                     tref);
      }
      // All eight compare ops with R16 compare TXL nearest.
      {
        Desc d;
        d.base = tfmts[1].base; d.width = 4; d.height = 4; d.pitch = 8;
        d.format = 13; d.mipCount = 3; d.layerCount = 0;
        uint32_t tu[32]{}, tv[32]{}, tlod[32]{};
        for (int l = 0; l < 4; l++) {
          float uu = 0.12f + 0.22f * l, vv = 0.83f - 0.19f * l;
          float ll = 0.0f + 0.9f * l;
          std::memcpy(&tu[l], &uu, 4);
          std::memcpy(&tv[l], &vv, 4);
          std::memcpy(&tlod[l], &ll, 4);
        }
        for (uint32_t op = 0; op < 8; op++) {
          Desc dtxl = d;
          dtxl.flags = (1u << 6) | (op << 16) | (15u << 23);
          writeDesc(0x900, dtxl);
          pulseInvalidate();
          uint32_t tref[32]{};
          float rr[4] = {0.31f, 0.62f, 0.17f, 0.88f};
          for (int l = 0; l < 4; l++) {
            std::memcpy(&tref[l], &rr[l], 4);
          }
          char nm[128];
          std::snprintf(nm, sizeof nm,
                        "R16 compare TXL op %u nearest", op);
          runModelCase(nm, dtxl, false, false, 0xf, tu, tv, true, tlod,
                       tref);
        }
      }
      // Explicit mip/Lod clamping contract: uniform per-mip depth selects the
      // compared mip, negative/NaN/inf Lod clamp to 0, large Lod clamps to
      // the last mip (R8 mip0=40 fail, mip1=140 pass, mip2=240 pass LEQUAL).
      {
        Desc du;
        du.base = 0xc4000; du.width = 4; du.height = 4; du.pitch = 4;
        du.format = 12; du.mipCount = 3; du.layerCount = 0; du.filter = 0;
        du.flags = (1u << 6) | (3u << 16) | (15u << 23);
        const uint8_t vals[3] = {40u, 140u, 240u};
        for (uint32_t m = 0; m < 3; m++) {
          Level l = levelOf(du, m, 0);
          std::memset(&mem[l.base], vals[m], l.pitch * l.h);
        }
        writeDesc(0x900, du);
        pulseInvalidate();
        uint32_t tu[32]{}, tv[32]{}, tlod[32]{}, tref[32]{};
        const float fl[8] = {0.0f, 1.0f, 2.0f, -2.0f, 33.0f,
                             NAN, INFINITY, 0.5f};
        const bool pass[8] = {false, true, true, false, true,
                              false, false, true};
        for (int l = 0; l < 8; l++) {
          float uu = 0.5f, vv = 0.5f, rr = 0.5f;
          std::memcpy(&tu[l], &uu, 4);
          std::memcpy(&tv[l], &vv, 4);
          if (l == 5) tlod[l] = 0x7fc00000u;       // NaN Lod -> 0
          else if (l == 6) tlod[l] = 0x7f800000u;  // +inf Lod -> 0
          else std::memcpy(&tlod[l], &fl[l], 4);
          std::memcpy(&tref[l], &rr, 4);
        }
        Sample got = runTmu(false, 0x900, 0xff, tu, tv, 200000, true, tlod,
                            tref);
        check(!got.fault, "compare TXL Lod clamp accepted");
        if (!got.fault) {
          for (int l = 0; l < 8; l++) {
            uint32_t w = f2b(pass[l] ? 1.0f : 0.0f);
            bool ok = got.r[l] == w && got.g[l] == w &&
                      got.b[l] == w && got.a[l] == w;
            if (!ok)
              std::printf("FAIL compare TXL Lod clamp lane %d got "
                          "(%08x %08x %08x %08x) want %08x\n",
                          l, got.r[l], got.g[l], got.b[l], got.a[l], w);
            check(ok, "compare TXL Lod clamp / mip selection");
          }
        }
      }
      // Border depth compare with explicit Lod: transparent-black border
      // raw=0 fails LEQUAL ref 0.5; opaque-white raw=max passes.
      for (const TxlFmt &tf : tfmts) {
        Desc db;
        db.base = tf.base; db.width = 4; db.height = 4;
        db.pitch = 4u * (tf.fmt == 12 ? 1u : tf.fmt == 15 ? 4u : 2u);
        db.format = tf.fmt; db.mipCount = 1; db.layerCount = 0;
        db.wrapU = 3; db.wrapV = 3;
        uint32_t bu[32]{}, bv[32]{}, blod[32]{}, bref[32]{};
        float uu = -0.25f, vv = 0.5f, ll = 1.0f, rr = 0.5f;
        for (int l = 0; l < 2; l++) {
          std::memcpy(&bu[l], &uu, 4);
          std::memcpy(&bv[l], &vv, 4);
          std::memcpy(&blod[l], &ll, 4);
          std::memcpy(&bref[l], &rr, 4);
        }
        for (uint32_t bm = 0; bm < 3; bm += 2) {
          Desc ddb = db;
          ddb.flags = (1u << 6) | (3u << 16) | (bm << 2) | (15u << 23);
          writeDesc(0x900, ddb);
          pulseInvalidate();
          char nm[128];
          std::snprintf(nm, sizeof nm,
                        "%s compare TXL border mode %u", tf.name, bm);
          runModelCase(nm, ddb, false, false, 0x2, bu, bv, true, blod,
                       bref);
          Sample s = runTmu(false, 0x900, 0x1, bu, bv, 200000, true, blod,
                            bref);
          const bool pass = bm == 2;
          uint32_t w = f2b(pass ? 1.0f : 0.0f);
          check(!s.fault && s.r[0] == w && s.g[0] == w &&
                s.b[0] == w && s.a[0] == w,
                "compare TXL border depth exact");
        }
      }
      // 2D-array R8 compare TXL (two layers, explicit Lod, nearest+linear).
      {
        Desc da;
        da.base = 0xc5000; da.width = 4; da.height = 4; da.pitch = 4;
        da.format = 12; da.mipCount = 1; da.layerCount = 2;
        da.flags = (1u << 7) | (1u << 6) | (3u << 16) | (15u << 23);
        for (uint32_t ly = 0; ly < 2; ly++) {
          Level l = levelOf(da, 0, ly);
          for (uint32_t y = 0; y < 4; y++)
            for (uint32_t x = 0; x < 4; x++)
              mem[l.base + y * l.pitch + x] = static_cast<uint8_t>(
                  (ly == 0 ? 25u + x * 39u + y * 71u
                           : 220u - x * 37u - y * 67u) & 0xffu);
        }
        uint32_t au[32]{}, av[32]{}, alod[32]{}, aref[32]{};
        uint32_t alayer[32]{};
        for (int l = 0; l < 4; l++) {
          float uu = 0.1f + 0.23f * l, vv = 0.87f - 0.18f * l;
          float ll = 0.25f + 0.75f * l, rr = 0.2f + 0.16f * l;
          std::memcpy(&au[l], &uu, 4);
          std::memcpy(&av[l], &vv, 4);
          std::memcpy(&alod[l], &ll, 4);
          std::memcpy(&aref[l], &rr, 4);
          alayer[l] = f2b(static_cast<float>(l & 1));
        }
        writeDesc(0x900, da);
        pulseInvalidate();
        runModelCase("array R8 compare TXL nearest per layer", da, false,
                     false, 0xf, au, av, true, alod, aref, false, nullptr,
                     nullptr, nullptr, nullptr, alayer);
        Desc dal = da;
        dal.filter = 1;
        writeDesc(0x900, dal);
        pulseInvalidate();
        runModelCase("array R8 compare TXL linear PCF per layer", dal, false,
                     true, 0xf, au, av, true, alod, aref, false, nullptr,
                     nullptr, nullptr, nullptr, alayer);
      }
      // 3D volume R8 compare TXL (nearest + linear PCF, explicit Lod, W).
      {
        Desc dv;
        dv.base = 0xc6000; dv.width = 4; dv.height = 4; dv.pitch = 4;
        dv.format = 12; dv.mipCount = 1; dv.layerCount = 2;
        dv.flags = (1u << 28) | (1u << 6) | (3u << 16) | (15u << 23);
        for (uint32_t z = 0; z < 2; z++) {
          Level l = levelOf(dv, 0, 0);
          for (uint32_t y = 0; y < 4; y++)
            for (uint32_t x = 0; x < 4; x++)
              mem[l.base + z * l.slice + y * l.pitch + x] =
                  static_cast<uint8_t>((z ? 225u - x * 37u - y * 41u
                                          : 20u + x * 39u + y * 43u) &
                                       0xffu);
        }
        uint32_t vu[32]{}, vv[32]{}, vlod[32]{}, vref[32]{}, vw[32]{};
        for (int l = 0; l < 4; l++) {
          float uu = 0.15f + 0.21f * l, vvv = 0.81f - 0.17f * l;
          float ww = 0.2f + 0.3f * l, ll = 0.0f + 0.5f * l;
          float rr = 0.3f + 0.12f * l;
          std::memcpy(&vu[l], &uu, 4);
          std::memcpy(&vv[l], &vvv, 4);
          std::memcpy(&vw[l], &ww, 4);
          std::memcpy(&vlod[l], &ll, 4);
          std::memcpy(&vref[l], &rr, 4);
        }
        writeDesc(0x900, dv);
        pulseInvalidate();
        runModelCase("volume R8 compare TXL nearest", dv, false, false, 0xf,
                     vu, vv, true, vlod, vref, false, nullptr, nullptr,
                     nullptr, nullptr, vw);
        Desc dvl = dv;
        dvl.filter = 1;
        writeDesc(0x900, dvl);
        pulseInvalidate();
        runModelCase("volume R8 compare TXL linear PCF", dvl, false, true,
                     0xf, vu, vv, true, vlod, vref, false, nullptr, nullptr,
                     nullptr, nullptr, vw);
      }
    }

    // Bounded B1 raw-depth TLD: compare-enabled D32_SFLOAT returns raw depth
    // in channel 0, zero G/B and alpha 1.0 (compiler OpImageDrefGather path).
    {
      uint32_t tx[32]{}, ty[32]{};
      for (int l = 0; l < 32; l++) {
        tx[l] = static_cast<uint32_t>(l % 4);
        ty[l] = static_cast<uint32_t>((l / 4) % 4);
      }
      Desc dtld = dd32;
      dtld.flags = (1u << 6) | (3u << 16);  // LEQUAL
      writeDesc(0x900, dtld);
      pulseInvalidate();
      runModelCase("D32 compare raw-depth TLD", dtld, true, false, 0xff,
                   tx, ty, false, nullptr, refs);
      // 2D-array raw-depth TLD (second layer at the packed layer stride).
      Desc dtlda = dd32;
      dtlda.flags = (1u << 6) | (1u << 7) | (3u << 16);
      dtlda.layerCount = 2;
      dtlda.base = 0x11c00;
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++) {
          put32(dtlda.base + y * dtlda.pitch + 4 * x,
                f2b(0.01f + 0.05f * x + 0.07f * y));
          put32(dtlda.base + 0x40 + y * dtlda.pitch + 4 * x,
                f2b(0.31f + 0.05f * x + 0.07f * y));
        }
      uint32_t layers[32]{};
      for (int l = 0; l < 32; l++) layers[l] = (l & 1) ? 1u : 0u;
      writeDesc(0x900, dtlda);
      pulseInvalidate();
      runModelCase("D32 array compare raw-depth TLD", dtlda, true, false,
                   0xff, tx, ty, false, nullptr, refs, false, nullptr,
                   nullptr, nullptr, nullptr, layers);
      // Narrow shadow formats return their zero-extended raw integer words in
      // channel 0 through the same bounded B1 raw-depth TLD path.
      struct RawCase { Desc d; const char *name; };
      RawCase rawcases[] = {
          {dr8, "R8 compare raw-depth TLD"},
          {dr16, "R16 compare raw-depth TLD"},
          {dd16, "D16 compare raw-depth TLD"},
      };
      for (const RawCase &rc : rawcases) {
        Desc drd = rc.d;
        drd.flags = (1u << 6) | (3u << 16);
        writeDesc(0x900, drd);
        pulseInvalidate();
        runModelCase(rc.name, drd, true, false, 0xff, tx, ty, false,
                     nullptr, refs);
      }
      // Non-identity view swizzle is bypassed by raw-depth TLD (the compiler
      // applies the swizzle to the DrefGather compare result).
      Desc drswz = dd16;
      drswz.flags = (1u << 6) | (3u << 16);
      drswz.swizzle = 4u | (5u << 3) | (3u << 6) | (6u << 9);
      writeDesc(0x900, drswz);
      pulseInvalidate();
      runModelCase("D16 compare raw-depth TLD ignores view swizzle",
                   drswz, true, false, 0xff, tx, ty, false, nullptr, refs);
    }

    // Bounded RTL depth/stencil input-attachment TLD decode (additive format
    // IDs 120..127): D16/D32/X8D24/D24S8/D32S8 depth and S8/D24S8/D32S8
    // stencil aspects match the RefBackend linear-layout contract.
    {
      uint32_t tx[32]{}, ty[32]{};
      for (int l = 0; l < 16; l++) {
        tx[l] = static_cast<uint32_t>(l % 4);
        ty[l] = static_cast<uint32_t>(l / 4);
      }
      const uint64_t dsBase = 0xb0000;
      auto set_px = [&](uint64_t p, const uint8_t *bytes, uint32_t n) {
        for (uint32_t i = 0; i < n; i++) mem[p + i] = bytes[i];
      };
      // D16_UNORM depth.
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++) {
          const uint32_t i = y * 4 + x;
          const uint16_t raw = static_cast<uint16_t>(
              i == 0 ? 0 : i == 1 ? 1 : i == 2 ? 0xffff :
              i == 3 ? 0x8000 : (0x1234u + i * 0x1111u) & 0xffffu);
          const uint64_t p = dsBase + y * 8 + x * 2;
          mem[p] = raw & 0xff;
          mem[p + 1] = raw >> 8;
        }
      {
        Desc d; d.base = dsBase; d.width = 4; d.height = 4; d.pitch = 8;
        d.filter = 0; d.wrapU = 0; d.wrapV = 0;
        d.format = 120; d.mipCount = 1; d.flags = 0; d.layerCount = 0;
        writeDesc(0x900, d);
        pulseInvalidate();
        runModelCase("input D16 depth TLD", d, true, false, 0xffff, tx, ty);
      }
      // D32_SFLOAT depth.
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++) {
          const uint32_t i = y * 4 + x;
          const uint32_t bits =
              i == 0 ? f2b(0.0f) : i == 1 ? f2b(1.0f) :
              i == 2 ? f2b(0.25f) : i == 3 ? f2b(0.33333334f) :
              i == 4 ? 0x7fc00000u : f2b(0.01f * i);
          put32(dsBase + y * 16 + x * 4, bits);
        }
      {
        Desc d; d.base = dsBase; d.width = 4; d.height = 4; d.pitch = 16;
        d.filter = 0; d.wrapU = 0; d.wrapV = 0;
        d.format = 121; d.mipCount = 1; d.flags = 0; d.layerCount = 0;
        writeDesc(0x900, d);
        pulseInvalidate();
        runModelCase("input D32 depth TLD", d, true, false, 0xffff, tx, ty);
      }
      // X8_D24_UNORM_PACK32 depth (top byte ignored).
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++) {
          const uint32_t i = y * 4 + x;
          const uint32_t d24 =
              i == 0 ? 0u : i == 1 ? 0xffffffu :
              i == 2 ? 0x800000u : (0x012345u + i * 0x020305u) & 0xffffffu;
          put32(dsBase + y * 16 + x * 4,
                (0xa5u << 24) | d24);
        }
      {
        Desc d; d.base = dsBase; d.width = 4; d.height = 4; d.pitch = 16;
        d.filter = 0; d.wrapU = 0; d.wrapV = 0;
        d.format = 122; d.mipCount = 1; d.flags = 0; d.layerCount = 0;
        writeDesc(0x900, d);
        pulseInvalidate();
        runModelCase("input X8D24 depth TLD", d, true, false, 0xffff, tx, ty);
      }
      // S8_UINT stencil (raw 8-bit integer, alpha 1).
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++) {
          const uint32_t i = y * 4 + x;
          mem[dsBase + y * 4 + x] = static_cast<uint8_t>(
              i == 0 ? 0 : i == 1 ? 255 : (i * 17 + 3) & 0xff);
        }
      {
        Desc d; d.base = dsBase; d.width = 4; d.height = 4; d.pitch = 4;
        d.filter = 0; d.wrapU = 0; d.wrapV = 0;
        d.format = 123; d.mipCount = 1; d.flags = 0; d.layerCount = 0;
        writeDesc(0x900, d);
        pulseInvalidate();
        runModelCase("input S8 stencil TLD", d, true, false, 0xffff, tx, ty);
      }
      // D24_UNORM_S8_UINT packed depth+stencil aspects.
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++) {
          const uint32_t i = y * 4 + x;
          const uint32_t d24 = (0x040201u * (i + 1)) & 0xffffffu;
          const uint32_t st = (i * 19 + 7) & 0xffu;
          put32(dsBase + y * 16 + x * 4, (st << 24) | d24);
        }
      {
        Desc d; d.base = dsBase; d.width = 4; d.height = 4; d.pitch = 16;
        d.filter = 0; d.wrapU = 0; d.wrapV = 0;
        d.format = 124; d.mipCount = 1; d.flags = 0; d.layerCount = 0;
        writeDesc(0x900, d);
        pulseInvalidate();
        runModelCase("input D24S8 depth TLD", d, true, false, 0xffff, tx,
                     ty);
        d.format = 125;
        writeDesc(0x900, d);
        pulseInvalidate();
        runModelCase("input D24S8 stencil TLD", d, true, false, 0xffff, tx,
                     ty);
      }
      // D32_SFLOAT_S8_UINT interleaved 8-byte depth+stencil aspects.
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++) {
          const uint32_t i = y * 4 + x;
          const uint64_t p = dsBase + y * 32 + x * 8;
          put32(p, i == 0 ? 0u : i == 1 ? 0x3f800000u :
                    f2b(0.0625f * i));
          mem[p + 4] = static_cast<uint8_t>((i * 23 + 5) & 0xff);
          for (uint32_t z = 5; z < 8; z++) mem[p + z] = 0x5a;
        }
      {
        Desc d; d.base = dsBase; d.width = 4; d.height = 4; d.pitch = 32;
        d.filter = 0; d.wrapU = 0; d.wrapV = 0;
        d.format = 126; d.mipCount = 1; d.flags = 0; d.layerCount = 0;
        writeDesc(0x900, d);
        pulseInvalidate();
        runModelCase("input D32S8 depth TLD", d, true, false, 0xffff, tx,
                     ty);
        d.format = 127;
        writeDesc(0x900, d);
        pulseInvalidate();
        runModelCase("input D32S8 stencil TLD", d, true, false, 0xffff, tx,
                     ty);
      }
      // Unsupported forms stay loud (TLD-only, canonical one-mip 1x
      // descriptor, aligned linear layout).
      Desc base;
      base.base = dsBase; base.width = 4; base.height = 4; base.pitch = 8;
      base.filter = 0; base.wrapU = 0; base.wrapV = 0;
      base.format = 120; base.mipCount = 1; base.flags = 0;
      base.layerCount = 0;
      struct DsBad { Desc d; bool tld; const char *what; };
      DsBad ds_bads[] = {
          {base, false, "input D16 descriptor rejects TEX"},
          {base, false, "input D16 descriptor rejects TXL"},
          {base, false, "input D16 descriptor rejects GRAD"},
      };
      for (size_t bi = 0; bi < sizeof(ds_bads) / sizeof(ds_bads[0]); bi++) {
        Desc d = ds_bads[bi].d;
        writeDesc(0x900, d);
        pulseInvalidate();
        Sample r = runTmu(ds_bads[bi].tld, 0x900, 0x1, tx, ty, 200000,
                          bi == 1, nullptr, nullptr, bi == 2);
        check(r.fault && r.code == 1, ds_bads[bi].what);
      }
      {
        Desc d = base;
        d.flags = 1u << 6;
        writeDesc(0x900, d);
        pulseInvalidate();
        Sample r = runTmu(true, 0x900, 0x1, tx, ty);
        check(r.fault && r.code == 1, "input D16 non-zero flags fault");
        d = base; d.mipCount = 2;
        writeDesc(0x900, d);
        pulseInvalidate();
        r = runTmu(true, 0x900, 0x1, tx, ty);
        check(r.fault && r.code == 1, "input D16 mip count 2 fault");
        d = base; d.layerCount = 4;
        writeDesc(0x900, d);
        pulseInvalidate();
        r = runTmu(true, 0x900, 0x1, tx, ty);
        check(r.fault && r.code == 1, "input D16 layer count 4 fault");
        d = base; d.filter = 1;
        writeDesc(0x900, d);
        pulseInvalidate();
        r = runTmu(true, 0x900, 0x1, tx, ty);
        check(r.fault && r.code == 1, "input D16 linear filter fault");
        d = base; d.wrapU = 1;
        writeDesc(0x900, d);
        pulseInvalidate();
        r = runTmu(true, 0x900, 0x1, tx, ty);
        check(r.fault && r.code == 1, "input D16 repeat wrap fault");
        d = base; d.base = dsBase + 1;
        writeDesc(0x900, d);
        pulseInvalidate();
        r = runTmu(true, 0x900, 0x1, tx, ty);
        check(r.fault && r.code == 1, "input D16 unaligned base fault");
        d = base; d.pitch = 6;
        writeDesc(0x900, d);
        pulseInvalidate();
        r = runTmu(true, 0x900, 0x1, tx, ty);
        check(r.fault && r.code == 1, "input D16 unaligned row pitch fault");
        d = base; d.format = 175;
        writeDesc(0x900, d);
        pulseInvalidate();
        r = runTmu(true, 0x900, 0x1, tx, ty);
        check(r.fault && r.code == 1, "format ID above 174 fault");
      }
    }

    // CLAMP_TO_BORDER interaction: compare against the border depth.
    for (uint32_t border = 0; border < 3; border++) {
      Desc db = dd16;
      db.wrapU = 3;
      db.wrapV = 3;
      db.flags = (1u << 6) | (border << 2) | (3u << 16);  // LEQUAL
      writeDesc(0x900, db);
      pulseInvalidate();
      float bou[4] = {-0.1f, 1.1f, 0.5f, 2.0f};
      float bov[4] = {0.5f, 0.5f, -0.2f, 0.5f};
      for (int l = 0; l < 4; l++) {
        std::memcpy(&u[l], &bou[l], 4);
        std::memcpy(&v[l], &bov[l], 4);
      }
      const char *bn[3] = {"compare transparent border",
                           "compare opaque black border",
                           "compare opaque white border"};
      runModelCase(bn[border], db, false, false, 0xf, u, v, false, nullptr,
                   refs);
    }
  }

  // ------------------------------------------------------------------
  // G6.6e: bounded fixed-LOD anisotropy (1/2/4 taps along U).
  // ------------------------------------------------------------------
  {
    float au[8] = {0.0f, 0.13f, 0.27f, 0.41f, 0.55f, 0.69f, 0.83f, 0.97f};
    float av[8] = {0.07f, 0.23f, 0.39f, 0.51f, 0.67f, 0.79f, 0.91f, 0.15f};
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &au[l], 4);
      std::memcpy(&v[l], &av[l], 4);
    }
    // RGBA8 8x8 at 0x20000, distinct texels.
    Desc da; da.base = 0x20000; da.width = 8; da.height = 8; da.pitch = 32;
    for (uint32_t y = 0; y < 8; y++)
      for (uint32_t x = 0; x < 8; x++)
        putTexel(da.base, da.pitch, x, y,
                 static_cast<uint8_t>(17 + x * 21 + y * 5),
                 static_cast<uint8_t>(203 - x * 7 - y * 11),
                 static_cast<uint8_t>(x * 30 + y), 200 + y);
    for (uint32_t code = 1; code <= 2; code++) {
      for (uint32_t filt = 0; filt <= 1; filt++) {
        Desc dan = da;
        dan.flags = code << 4;
        dan.filter = filt;
        writeDesc(0x900, dan);
        pulseInvalidate();
        char name[96];
        std::snprintf(name, sizeof name, "aniso %ux %s clamp",
                      1u << code, filt ? "linear" : "nearest");
        runModelCase(name, dan, false, filt != 0, 0xff, u, v);
      }
    }
    for (uint32_t code = 1; code <= 2; code++) {
      Desc dan = da;
      dan.flags = code << 4;
      dan.wrapU = 1;
      dan.wrapV = 1;
      writeDesc(0x900, dan);
      pulseInvalidate();
      char name[96];
      std::snprintf(name, sizeof name, "aniso %ux nearest repeat", 1u << code);
      runModelCase(name, dan, false, false, 0xff, u, v);
    }
    for (uint32_t code = 1; code <= 2; code++) {
      Desc dan = da;
      dan.flags = (code << 4) | (2u << 2);
      dan.wrapU = 3;
      dan.wrapV = 3;
      writeDesc(0x900, dan);
      pulseInvalidate();
      float bou[4] = {-0.2f, 1.2f, 0.4f, 0.6f};
      float bov[4] = {0.4f, 0.4f, -0.3f, 1.3f};
      for (int l = 0; l < 4; l++) {
        std::memcpy(&u[l], &bou[l], 4);
        std::memcpy(&v[l], &bov[l], 4);
      }
      char name[96];
      std::snprintf(name, sizeof name, "aniso %ux border white", 1u << code);
      runModelCase(name, dan, false, false, 0xf, u, v);
    }

    // Anisotropy + trilinear over the existing 8x8 mip ladder.
    for (uint32_t code = 1; code <= 2; code++) {
      Desc dat = dm;
      dat.filter = 1;
      dat.flags = 2u | (code << 4);
      writeDesc(0x900, dat);
      pulseInvalidate();
      float tl[8] = {0.0f, 0.3f, 0.7f, 1.0f, 1.3f, 1.7f, 2.2f, 2.8f};
      for (int l = 0; l < 8; l++) {
        std::memcpy(&u[l], &mu, 4);
        std::memcpy(&v[l], &mv, 4);
        std::memcpy(&lodBits[l], &tl[l], 4);
      }
      char name[96];
      std::snprintf(name, sizeof name, "aniso %ux trilinear", 1u << code);
      runModelCase(name, dat, false, true, 0xff, u, v, true, lodBits);
    }

    // G6.6i: TEX.GRAD derivative-ratio major-axis selection.  Horizontal
    // (U major) and vertical (V major) stretch, 1/2/4 tap ratio tiers,
    // diagonal derivatives, clamp/repeat/border and trilinear interaction.
    {
      uint32_t dxu[32]{}, dxv[32]{}, dyu[32]{}, dyv[32]{};
      auto setf = [](uint32_t *arr, int l, float val) {
        std::memcpy(&arr[l], &val, 4);
      };
      // Lane 0: U-stretch ratio 4 (ddx_u = 0.125, ddy_v = 0.03125) -> U, 4
      // taps, rho = 1 (LOD 0).
      setf(dxu, 0, 0.125f); setf(dyv, 0, 0.03125f);
      // Lane 1: V-stretch ratio 4 (ddx_v = 0.125, ddy_u = 0.03125) -> V, 4
      // taps.
      setf(dxv, 1, 0.125f); setf(dyu, 1, 0.03125f);
      // Lane 2: U-stretch ratio 2 -> U, 2 taps.
      setf(dxu, 2, 0.125f); setf(dyv, 2, 0.0625f);
      // Lane 3: V-stretch ratio 2 -> V, 2 taps.
      setf(dxv, 3, 0.125f); setf(dyu, 3, 0.0625f);
      // Lane 4: isotropic ratio 1 -> 1 tap (ties do not matter).
      setf(dxu, 4, 0.125f); setf(dyv, 4, 0.125f);
      // Lane 5: diagonal equal axis lengths -> 1 tap (bounded major-axis
      // filter does not attempt a rotated/elliptical footprint).
      setf(dxu, 5, 0.125f); setf(dxv, 5, 0.125f);
      setf(dyu, 5, 0.125f); setf(dyv, 5, 0.125f);
      // Lane 6: diagonal with U length 4x V length -> U, 4 taps.
      setf(dxu, 6, 0.125f); setf(dxv, 6, 0.03125f);
      setf(dyu, 6, 0.125f); setf(dyv, 6, 0.03125f);
      // Lane 7: zero minor axis (V derivative zero) -> sampler maximum.
      setf(dxu, 7, 0.125f);
      // Lanes 8..15 mirror 0..7 for 2x/4x clamp/linear variants.
      for (int l = 8; l < 16; l++) {
        dxu[l] = dxu[l - 8]; dxv[l] = dxv[l - 8];
        dyu[l] = dyu[l - 8]; dyv[l] = dyv[l - 8];
      }
      float gu[16] = {0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f,
                      0.7f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f};
      float gv[16] = {0.7f, 0.7f, 0.7f, 0.7f, 0.2f, 0.2f, 0.2f, 0.2f,
                      0.2f, 0.2f, 0.2f, 0.2f, 0.7f, 0.7f, 0.7f, 0.7f};
      for (int l = 0; l < 16; l++) {
        std::memcpy(&u[l], &gu[l], 4);
        std::memcpy(&v[l], &gv[l], 4);
      }
      Desc dg = da;
      dg.flags = 15u << 23;  // no maxLod clamp
      dg.filter = 0;
      writeDesc(0x900, dg);
      pulseInvalidate();
      runModelCase("TEX.GRAD aniso 4x nearest U/V/diag", dg, false, false,
                   0xffff, u, v, false, nullptr, nullptr, true,
                   dxu, dxv, dyu, dyv);

      Desc dg2 = dg;
      dg2.flags = (1u << 4) | (15u << 23);  // sampler max 2x caps ratio 4
      writeDesc(0x900, dg2);
      pulseInvalidate();
      runModelCase("TEX.GRAD aniso 2x cap nearest", dg2, false, false,
                   0xffff, u, v, false, nullptr, nullptr, true,
                   dxu, dxv, dyu, dyv);

      Desc dglin = dg;
      dglin.filter = 1;
      writeDesc(0x900, dglin);
      pulseInvalidate();
      runModelCase("TEX.GRAD aniso 4x linear", dglin, false, true,
                   0xffff, u, v, false, nullptr, nullptr, true,
                   dxu, dxv, dyu, dyv);

      // Repeat and clamp-to-border with vertical-stretch derivatives.
      Desc dgr = dg2;
      dgr.wrapU = 1; dgr.wrapV = 1;
      writeDesc(0x900, dgr);
      pulseInvalidate();
      float ru[4] = {-0.25f, 1.25f, 0.5f, 0.5f};
      float rv[4] = {0.5f, 0.5f, -0.25f, 1.25f};
      for (int l = 0; l < 4; l++) {
        std::memcpy(&u[l], &ru[l], 4);
        std::memcpy(&v[l], &rv[l], 4);
      }
      runModelCase("TEX.GRAD aniso 2x repeat V/U", dgr, false, false, 0xf,
                   u, v, false, nullptr, nullptr, true, dxu, dxv, dyu, dyv);

      Desc dgb = dg;
      dgb.wrapU = 3; dgb.wrapV = 3;
      dgb.flags = (2u << 2) | (15u << 23);
      writeDesc(0x900, dgb);
      pulseInvalidate();
      float bu[4] = {-0.2f, 1.2f, 0.4f, 0.6f};
      float bv[4] = {0.4f, 0.4f, -0.3f, 1.3f};
      for (int l = 0; l < 4; l++) {
        std::memcpy(&u[l], &bu[l], 4);
        std::memcpy(&v[l], &bv[l], 4);
      }
      runModelCase("TEX.GRAD aniso 4x border white", dgb, false, false, 0xf,
                   u, v, false, nullptr, nullptr, true, dxu, dxv, dyu, dyv);

      // LOD interaction: ddx_u = 0.375 (rho=3 -> LOD 1.5) with a 4x V-major
      // ratio via ddy_u = 0.03125; trilinear blends taps on both mips.
      uint32_t ldxu[4]{}, ldxv[4]{}, ldyu[4]{}, ldyv[4]{};
      setf(ldxu, 0, 0.375f); setf(ldyu, 0, 0.03125f);
      setf(ldxv, 1, 0.375f); setf(ldyv, 1, 0.03125f);
      setf(ldxu, 2, 0.25f); setf(ldyv, 2, 0.0625f);   // rho 2, ratio 4
      setf(ldxv, 3, 0.25f); setf(ldyu, 3, 0.0625f);   // rho 2, ratio 4 V
      for (int l = 0; l < 4; l++) {
        std::memcpy(&u[l], &mu, 4);
        std::memcpy(&v[l], &mv, 4);
      }
      Desc dgt = dm;
      dgt.filter = 1;
      dgt.flags = 2u | (2u << 4) | (15u << 23);
      writeDesc(0x900, dgt);
      pulseInvalidate();
      runModelCase("TEX.GRAD aniso 4x trilinear LOD interaction", dgt,
                   false, true, 0xf, u, v, false, nullptr, nullptr, true,
                   ldxu, ldxv, ldyu, ldyv);
    }
  }
  // ------------------------------------------------------------------
  // G6.6o: rotated elliptical anisotropy (covariance/eigenvector, minor-axis
  // LOD, 1/2/4/8 tap budget) and implicit-LOD cube/cube-array shadow compare.
  // ------------------------------------------------------------------
  {
    Desc de = d;
    de.base = 0x24000; de.width = 8; de.height = 8; de.pitch = 32;
    for (uint32_t y = 0; y < 8; y++)
      for (uint32_t x = 0; x < 8; x++)
        putTexel(de.base, de.pitch, x, y,
                 static_cast<uint8_t>(11 + x * 23 + y * 7),
                 static_cast<uint8_t>(201 - x * 5 - y * 13),
                 static_cast<uint8_t>(31 + x * 17 + y * 3), 240 - y);
    float eu[8] = {0.13f, 0.27f, 0.41f, 0.55f, 0.69f, 0.83f, 0.91f, 0.97f};
    float ev[8] = {0.71f, 0.19f, 0.63f, 0.37f, 0.81f, 0.09f, 0.53f, 0.47f};
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &eu[l], 4);
      std::memcpy(&v[l], &ev[l], 4);
    }
    uint32_t exu[8]{}, exv[8]{}, eyu[8]{}, eyv[8]{};
    auto setf = [](uint32_t *arr, int l, float val) {
      std::memcpy(&arr[l], &val, 4);
    };
    // Lanes 0..3: U-major ratio 8 (8-tap tier), lanes 4..5 / 6..7:
    // rotated +45 / -45 deg rank-1 footprints with zero minor (8 taps).
    for (int l = 0; l < 4; l++) {
      setf(exu, l, 0.125f);
      setf(eyv, l, 0.015625f);
    }
    for (int l = 4; l < 6; l++) {
      setf(exu, l, 0.25f);
      setf(exv, l, 0.25f);
    }
    for (int l = 6; l < 8; l++) {
      setf(exu, l, 0.25f);
      setf(exv, l, -0.25f);
    }
    Desc d8 = de;
    d8.flags = (3u << 4) | (15u << 23);
    writeDesc(0x900, d8);
    pulseInvalidate();
    runModelCase("TEX.GRAD aniso 8x rotated nearest", d8, false, false, 0xff,
                 u, v, false, nullptr, nullptr, true, exu, exv, eyu, eyv);
    Desc d8l = d8;
    d8l.filter = 1;
    writeDesc(0x900, d8l);
    pulseInvalidate();
    runModelCase("TEX.GRAD aniso 8x rotated linear", d8l, false, true, 0xff,
                 u, v, false, nullptr, nullptr, true, exu, exv, eyu, eyv);
    // Nonzero minor rotated ellipse (outside-diagonal covariance).
    uint32_t rxu[4]{}, rxv[4]{}, ryu[4]{}, ryv[4]{};
    for (int l = 0; l < 4; l++) {
      setf(rxu, l, 0.25f);
      setf(rxv, l, 0.25f);
      setf(ryu, l, 0.0f);
      setf(ryv, l, 0.5f);
    }
    Desc dr = d8l;
    dr.flags = (2u << 4) | (15u << 23);  // 4x cap
    writeDesc(0x900, dr);
    pulseInvalidate();
    runModelCase("TEX.GRAD aniso rotated covariance 4x", dr, false, true, 0xf,
                 u, v, false, nullptr, nullptr, true, rxu, rxv, ryu, ryv);
    // TEX fixed-LOD 8x along U extends the fixed-axis pattern to odd 16ths.
    Desc dt8 = de;
    dt8.flags = 3u << 4;
    writeDesc(0x900, dt8);
    pulseInvalidate();
    runModelCase("TEX aniso 8x fixed U nearest", dt8, false, false, 0xff, u, v);
    Desc dt8l = dt8; dt8l.filter = 1;
    writeDesc(0x900, dt8l);
    pulseInvalidate();
    runModelCase("TEX aniso 8x fixed U linear", dt8l, false, true, 0xff, u, v);
  }

  writeDesc(0x900, d);
  pulseInvalidate();

  // G6.6e loud rejections.
  {
    Desc dcmp = d; dcmp.flags = 1u << 6;  // compare on RGBA8
    Desc dnc; dnc.base = 0x11000; dnc.width = 4; dnc.height = 4;
    dnc.pitch = 8; dnc.format = 14;        // depth without compare enable
    Desc dlc = dnc; dlc.filter = 1;        // linear depth without compare
    Desc dac = d; dac.flags = (1u << 6) | (1u << 4);  // compare + aniso
    Desc dint = d; dint.format = 2; dint.flags = 1u << 4;  // integer + aniso
    Desc daniso = d; daniso.flags = 1u << 4;               // aniso + TLD
    // D16 compare + TLD is supported on 2D/array/cube; volume compare + TLD
    // remains a loud reject.
    Desc dctldv = dnc; dctldv.mipCount = 1; dctldv.layerCount = 4;
    dctldv.flags = (1u << 6) | (1u << 28);
    Desc dctc = dnc; dctc.width = 4; dctc.height = 4; dctc.pitch = 8;
    dctc.mipCount = 1; dctc.layerCount = 6;
    dctc.flags = (1u << 27) | (1u << 6);  // cube compare + raw TXL reject
    struct Bad2 { Desc d; bool tld; bool txl; const char *what; };
    Bad2 bads2[] = {{dcmp, false, false, "compare on RGBA8 faults"},
                    {dnc, false, false, "depth without compare faults"},
                    {dlc, false, false, "linear depth without compare faults"},
                    {dint, false, false, "anisotropy on integer format faults"},
                    {daniso, true, false, "anisotropy with TLD faults"},
                    {dctldv, true, false, "volume compare with TLD faults"},
                    {dctc, false, true, "cube compare with TXL faults"}};
    for (const Bad2 &b : bads2) {
      writeDesc(0x900, b.d);
      pulseInvalidate();
      Sample r = runTmu(b.tld, 0x900, 0x1, u, v, 200000, b.txl, nullptr,
                        nullptr);
      check(r.fault && r.code == 1, b.what);
    }
    // G6.6p: compare+anisotropy is accepted (exact cases are checked in the
    // dedicated volume/compare anisotropy section below).
    Desc dcga = dnc;
    dcga.flags = (1u << 6) | (1u << 4);
    writeDesc(0x900, dcga);
    pulseInvalidate();
    Sample rga = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                        nullptr, true, u, v, u, v);
    check(!rga.fault, "TEX.GRAD compare with anisotropy accepted");
  }

  // Loud rejection of unsupported formats, mip counts, strides and flags.
  struct Bad { Desc d; const char *what; };
  Desc df = d; df.format = 92;  // BC6/BC7 reserved IDs are rejected
  Desc dmi = d; dmi.mipCount = 14;
  Desc dst = d; dst.mipStride = 2;
  Desc dfl = d; dfl.flags = 1u << 31;  // reserved bit 31
  Desc dfl2 = d; dfl2.flags = 3u << 2;  // border colour 3 is unsupported
  Desc dil = d; dil.format = 2; dil.filter = 1;  // integer + linear
  Bad bads[] = {{df, "unsupported format faults"},
                {dmi, "mip count above 13 faults"},
                {dst, "unaligned mip stride faults"},
                {dfl, "reserved descriptor flag faults"},
                {dfl2, "unsupported border colour faults"},
                {dil, "integer format with linear filtering faults"}};
  for (const Bad &b : bads) {
    writeDesc(0x900, b.d);
    pulseInvalidate();
    Sample r = runTmu(false, 0x900, 0x1, u, v);
    check(r.fault && r.code == 1, b.what);
  }
  writeDesc(0x900, dm);
  pulseInvalidate();

  // Cache behaviour across mips: two TXL passes at different LODs fill
  // different lines; repeating the same instruction hits both.
  {
    uint32_t two[32]{};
    float lo[2] = {0.0f, 2.0f};
    for (int l = 0; l < 2; l++) std::memcpy(&two[l], &lo[l], 4);
    float cu = 0.5f;
    std::memcpy(&u[0], &cu, 4);
    std::memcpy(&v[0], &cu, 4);
    (void)runTmu(false, 0x900, 0x1, u, v, 200000, true, two);
    (void)runTmu(false, 0x900, 0x2, u, v, 200000, true, two);
    uint64_t before = memReqs;
    (void)runTmu(false, 0x900, 0x1, u, v, 200000, true, two);
    (void)runTmu(false, 0x900, 0x2, u, v, 200000, true, two);
    check(memReqs == before, "cache hits across mip levels");
  }

  // Cache behaviour: the same texel twice hits, invalidate forces a miss.
  uint64_t memBefore = memReqs;
  uint32_t hitMask = 0x1;
  float z = 0.0f;
  std::memcpy(&u[0], &z, 4);
  std::memcpy(&v[0], &z, 4);
  (void)runTmu(false, 0x900, hitMask, u, v);
  uint64_t afterFirst = memReqs;
  (void)runTmu(false, 0x900, hitMask, u, v);
  uint64_t afterSecond = memReqs;
  check(afterFirst > memBefore && afterSecond == afterFirst,
        "texture cache hits on a repeat sample");
  check(dut->io_stats_cache_hits > 0, "cache hit counter is non-zero");
  pulseInvalidate();
  (void)runTmu(false, 0x900, hitMask, u, v);
  check(memReqs > afterSecond, "invalidate drops the line (next sample misses)");

  // ------------------------------------------------------------------
  // G6.6j: bounded 2D array layers (flag bit 7, layer count in MIP_COUNT
  // high 16 bits, layer coordinate in ra+7, layer-major mip ladders).
  // ------------------------------------------------------------------
  {
    Desc da;
    da.base = 0x50000; da.width = 8; da.height = 8; da.pitch = 32;
    da.mipCount = 3; da.layerCount = 4; da.flags = 1u << 7;
    da.format = 0; da.filter = 0;
    for (uint32_t layer = 0; layer < 4; layer++) {
      for (uint32_t mip = 0; mip < 3; mip++) {
        Level l = levelOf(da, mip, layer);
        for (uint32_t y = 0; y < l.h; y++)
          for (uint32_t x = 0; x < l.w; x++)
            putTexel(l.base, l.pitch, x, y,
                     static_cast<uint8_t>(20 + layer * 53 + mip * 17 +
                                          x * 7 + y * 3),
                     static_cast<uint8_t>(210 - layer * 31 - mip * 9 -
                                          x * 5 + y * 11),
                     static_cast<uint8_t>(40 + layer * 19 + mip * 23 +
                                          x * 13 + y * 2),
                     static_cast<uint8_t>(255 - layer * 20 - mip * 10));
      }
    }
    writeDesc(0x900, da);
    pulseInvalidate();

    uint32_t layerF[32]{};
    float lf[8] = {0.0f, 1.0f, 2.0f, 3.0f, 0.49f, 0.5f, 1.5f, 2.5f};
    for (int l = 0; l < 8; l++) layerF[l] = f2b(lf[l]);
    float au[8] = {0.31f, 0.62f, 0.17f, 0.83f, 0.44f, 0.55f, 0.28f, 0.71f};
    float av[8] = {0.67f, 0.29f, 0.53f, 0.11f, 0.72f, 0.39f, 0.81f, 0.24f};
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &au[l], 4);
      std::memcpy(&v[l], &av[l], 4);
    }
    runModelCase("array nearest clamp layer selection", da, false, false,
                 0xff, u, v, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, layerF);
    Desc dal = da;
    dal.filter = 1;
    writeDesc(0x900, dal);
    pulseInvalidate();
    runModelCase("array linear clamp layer selection", dal, false, true,
                 0xff, u, v, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, layerF);

    // Layer conversion boundaries: -0.5 -> 0 (valid), -0.51 -> -1 (fault);
    // 0.5 -> 1 and 1.5 -> 2 (half-up).
    uint32_t roundL[32]{};
    float rl[8] = {-0.5f, -0.49f, 0.0f, 0.5f, 1.0f, 1.5f, 2.5f, 3.49f};
    for (int l = 0; l < 8; l++) roundL[l] = f2b(rl[l]);
    float ru[8] = {0.25f, 0.25f, 0.25f, 0.25f,
                   0.25f, 0.25f, 0.25f, 0.25f};
    float rv[8] = {0.75f, 0.75f, 0.75f, 0.75f,
                   0.75f, 0.75f, 0.75f, 0.75f};
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &ru[l], 4);
      std::memcpy(&v[l], &rv[l], 4);
    }
    writeDesc(0x900, da);
    pulseInvalidate();
    runModelCase("array layer rounding floor(x+0.5)", da, false, false,
                 0xff, u, v, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, roundL);

    // Repeat and border modes do not cross layers.
    Desc dar = dal;
    dar.wrapU = 1; dar.wrapV = 1;
    writeDesc(0x900, dar);
    pulseInvalidate();
    float rpu[4] = {-0.25f, 1.25f, 0.5f, 2.75f};
    float rpv[4] = {0.5f, -0.25f, 1.25f, 0.75f};
    for (int l = 0; l < 4; l++) {
      std::memcpy(&u[l], &rpu[l], 4);
      std::memcpy(&v[l], &rpv[l], 4);
      layerF[l] = f2b(static_cast<float>(l));
    }
    runModelCase("array linear repeat per layer", dar, false, true, 0xf,
                 u, v, false, nullptr, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, layerF);

    Desc dab = da;
    dab.wrapU = 3; dab.wrapV = 3; dab.flags = (1u << 7) | (2u << 2);
    writeDesc(0x900, dab);
    pulseInvalidate();
    float bpu[8] = {-0.2f, 1.2f, 0.4f, 0.6f, -0.2f, 1.2f, 0.4f, 0.6f};
    float bpv[8] = {0.4f, 0.4f, -0.3f, 1.3f, 0.4f, 0.4f, 0.4f, 0.4f};
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &bpu[l], 4);
      std::memcpy(&v[l], &bpv[l], 4);
      layerF[l] = f2b(static_cast<float>(l & 3));
    }
    runModelCase("array border per layer", dab, false, false, 0xff, u, v,
                 false, nullptr, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, layerF);

    // TXL trilinear across each layer's packed mip ladder.
    Desc datri = da;
    datri.filter = 1;
    datri.flags = (1u << 7) | 2u | (15u << 23);
    writeDesc(0x900, datri);
    pulseInvalidate();
    uint32_t lods[32]{};
    float lt[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 0.25f, 1.75f};
    for (int l = 0; l < 8; l++) lods[l] = f2b(lt[l]);
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &au[l], 4);
      std::memcpy(&v[l], &av[l], 4);
      layerF[l] = f2b(static_cast<float>(l & 3));
    }
    runModelCase("array TXL trilinear mip per layer", datri, false, true,
                 0xff, u, v, true, lods, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, layerF);

    // TEX.GRAD implicit LOD per layer.
    uint32_t gdxu[32]{}, gdyv[32]{};
    float gm[8] = {0.0625f, 0.125f, 0.1875f, 0.25f,
                   0.375f, 0.5f, 0.75f, 1.0f};
    for (int l = 0; l < 8; l++) {
      gdxu[l] = f2b(gm[l]);
      gdyv[l] = f2b(gm[(l + 3) & 7]);
    }
    Desc dag = da;
    dag.flags = (1u << 7) | (15u << 23);
    writeDesc(0x900, dag);
    pulseInvalidate();
    runModelCase("array TEX.GRAD implicit LOD per layer", dag, false, false,
                 0xff, u, v, false, nullptr, nullptr, true, gdxu, nullptr,
                 nullptr, gdyv, layerF);

    // TLD per layer (signed integer layer in ra+7).
    uint32_t layerI[32]{};
    int lxy[4] = {3, 1};
    for (int l = 0; l < 4; l++) {
      layerI[l] = static_cast<uint32_t>(l);
      std::memcpy(&u[l], &lxy[l & 1], 4);
      std::memcpy(&v[l], &lxy[(l & 1) ^ 1], 4);
    }
    writeDesc(0x900, da);
    pulseInvalidate();
    runModelCase("array TLD layer fetch", da, true, false, 0xf, u, v, false,
                 nullptr, nullptr, false, nullptr, nullptr, nullptr,
                 nullptr, layerI);

    // View baseMipLevel > 0 / partial mip range on an array: descriptor base
    // is the view's base mip (layer 0) with view-relative dimensions/mips,
    // and MIP_COUNT bit 15 makes MIP_STRIDE the absolute full-image layer
    // stride (0x150 = 256 + 64 + 16 bytes for da's 8x8/4x4/2x2 ladder).
    Desc dview = da;
    dview.base = da.base + 256;  // mip 1 of layer 0
    dview.width = 4; dview.height = 4; dview.pitch = 16;
    dview.mipCount = 2;
    dview.layerStrideMode = true;
    dview.mipStride = 336;
    writeDesc(0x900, dview);
    pulseInvalidate();
    uint32_t vu[32]{}, vv[32]{}, vlayer[32]{}, vlod[32]{};
    float vuf[8] = {0.11f, 0.37f, 0.63f, 0.89f, 0.23f, 0.51f, 0.77f, 0.41f};
    float vvf[8] = {0.83f, 0.29f, 0.71f, 0.17f, 0.58f, 0.34f, 0.66f, 0.42f};
    float vlodf[8] = {0.0f, 0.0f, 1.0f, 1.0f, 0.5f, 0.5f, 0.25f, 0.75f};
    for (int l = 0; l < 32; l++) {
      std::memcpy(&vu[l], &vuf[l & 7], 4);
      std::memcpy(&vv[l], &vvf[l & 7], 4);
      std::memcpy(&vlod[l], &vlodf[l & 7], 4);
      vlayer[l] = f2b(static_cast<float>(l & 3));
    }
    runModelCase("array baseMip=1 levelCount=2 nearest", dview, false, false,
                 0xff, vu, vv, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, vlayer);
    Desc dview_lin = dview;
    dview_lin.filter = 1;
    dview_lin.flags = (1u << 7) | 2u | (15u << 23);
    writeDesc(0x900, dview_lin);
    pulseInvalidate();
    runModelCase("array baseMip=1 levelCount=2 TXL relative LOD",
                 dview_lin, false, true, 0xff, vu, vv, true, vlod, nullptr,
                 false, nullptr, nullptr, nullptr, nullptr, vlayer);
    // TLD explicit relative LOD: 0 -> underlying mip 1, 1 -> mip 2.
    writeDesc(0x900, dview);
    pulseInvalidate();
    uint32_t tldx[32]{}, tldy[32]{}, tldl[32]{}, tldlayer[32]{};
    for (int l = 0; l < 32; l++) {
      tldx[l] = static_cast<uint32_t>(l & 1);
      tldy[l] = static_cast<uint32_t>((l >> 1) & 1);
      tldl[l] = static_cast<uint32_t>((l >> 3) & 1);
      tldlayer[l] = static_cast<uint32_t>(l % 3);
    }
    runModelCase("array baseMip=1 TLD relative LOD", dview, true, false,
                 0xffff, tldx, tldy, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, tldlayer, nullptr, false,
                 nullptr, nullptr, tldl);

    // Layer-stride mode validation faults loudly (code 1).
    {
      Desc bad = da;
      bad.flags = 0; bad.layerCount = 0;
      bad.layerStrideMode = true; bad.mipStride = 336;
      writeDesc(0x900, bad);
      pulseInvalidate();
      Sample r = runTmu(false, 0x900, 0x1, vu, vv);
      check(r.fault && r.code == 1,
            "layer-stride mode without array/cube faults code 1");
      bad = da;
      bad.layerStrideMode = true; bad.mipStride = 0;
      writeDesc(0x900, bad);
      pulseInvalidate();
      r = runTmu(false, 0x900, 0x1, vu, vv);
      check(r.fault && r.code == 1,
            "layer-stride mode without stride faults code 1");
      bad = da;
      bad.flags = (1u << 28) | (1u << 7);
      bad.layerCount = 1;
      bad.layerStrideMode = true; bad.mipStride = 336;
      writeDesc(0x900, bad);
      pulseInvalidate();
      r = runTmu(false, 0x900, 0x1, vu, vv);
      check(r.fault && r.code == 1,
            "layer-stride mode on volume faults code 1");
    }
    writeDesc(0x900, da);
    pulseInvalidate();

    // Integer RGBA8_UINT/SINT arrays (one mip, nearest/TLD).
    for (uint32_t ifmt = 2; ifmt <= 3; ifmt++) {
      Desc di;
      di.base = 0x52000; di.width = 4; di.height = 4; di.pitch = 16;
      di.mipCount = 1; di.layerCount = 3; di.flags = 1u << 7;
      di.format = ifmt;
      for (uint32_t layer = 0; layer < 3; layer++) {
        Level l = levelOf(di, 0, layer);
        for (uint32_t y = 0; y < 4; y++)
          for (uint32_t x = 0; x < 4; x++)
            putTexel(l.base, l.pitch, x, y,
                     static_cast<uint8_t>(10 + layer * 70 + x * 11),
                     static_cast<uint8_t>(200 - layer * 40 - y * 9),
                     static_cast<uint8_t>(30 + x * 30 + layer * 5),
                     static_cast<uint8_t>(250 - layer * 20 - y * 3));
      }
      writeDesc(0x900, di);
      pulseInvalidate();
      for (int l = 0; l < 3; l++) {
        layerI[l] = static_cast<uint32_t>(l);
        int x = l, y = 2 - l;
        std::memcpy(&u[l], &x, 4);
        std::memcpy(&v[l], &y, 4);
      }
      runModelCase(ifmt == 2 ? "array RGBA8_UINT TLD per layer"
                             : "array RGBA8_SINT TLD per layer",
                   di, true, false, 0x7, u, v, false, nullptr, nullptr,
                   false, nullptr, nullptr, nullptr, nullptr, layerI);
      for (int l = 0; l < 3; l++) {
        float fu = 0.2f + 0.13f * l, fv = 0.76f - 0.17f * l;
        std::memcpy(&u[l], &fu, 4);
        std::memcpy(&v[l], &fv, 4);
        layerF[l] = f2b(static_cast<float>(l));
      }
      runModelCase(ifmt == 2 ? "array RGBA8_UINT nearest per layer"
                             : "array RGBA8_SINT nearest per layer",
                   di, false, false, 0x7, u, v, false, nullptr, nullptr,
                   false, nullptr, nullptr, nullptr, nullptr, layerF);
    }

    // Depth compare arrays: R8 two layers, nearest and 2x2 linear PCF.
    {
      uint32_t drefs[32]{};
      Desc dd;
      dd.base = 0x54000; dd.width = 4; dd.height = 4; dd.pitch = 4;
      dd.mipCount = 1; dd.layerCount = 2;
      dd.flags = (1u << 7) | (1u << 6) | (3u << 16);  // LEQUAL
      dd.format = 12;
      for (uint32_t layer = 0; layer < 2; layer++) {
        Level l = levelOf(dd, 0, layer);
        for (uint32_t y = 0; y < 4; y++)
          for (uint32_t x = 0; x < 4; x++)
            mem[l.base + y * l.pitch + x] = static_cast<uint8_t>(
                (layer == 0 ? 10 + x * 40 + y * 80
                            : 230 - x * 40 - y * 80) & 0xff);
      }
      for (int l = 0; l < 4; l++) {
        float fu = 0.1f + 0.24f * l, fv = 0.86f - 0.19f * l;
        float ref = 0.25f + 0.15f * l;
        std::memcpy(&u[l], &fu, 4);
        std::memcpy(&v[l], &fv, 4);
        std::memcpy(&drefs[l], &ref, 4);
        layerF[l] = f2b(static_cast<float>(l & 1));
      }
      writeDesc(0x900, dd);
      pulseInvalidate();
      runModelCase("array R8 compare nearest per layer", dd, false, false,
                   0x7, u, v, false, nullptr, drefs, false, nullptr,
                   nullptr, nullptr, nullptr, layerF);
      Desc ddl = dd;
      ddl.filter = 1;
      writeDesc(0x900, ddl);
      pulseInvalidate();
      runModelCase("array R8 compare linear per layer", ddl, false, true,
                   0x7, u, v, false, nullptr, drefs, false, nullptr,
                   nullptr, nullptr, nullptr, layerF);
    }

    // BC1 array: each layer is a complete block ladder (32 bytes for 8x8).
    {
      Desc dbc;
      dbc.base = 0x56000; dbc.width = 8; dbc.height = 8;
      dbc.pitch = 16; dbc.format = 4; dbc.mipCount = 1;
      dbc.layerCount = 2; dbc.flags = 1u << 7;
      uint8_t blk[8];
      for (uint32_t layer = 0; layer < 2; layer++) {
        for (uint32_t by = 0; by < 2; by++)
          for (uint32_t bx = 0; bx < 2; bx++) {
            const uint16_t c0 = static_cast<uint16_t>(
                layer ? 0x001F : 0xF800);
            const uint16_t c1 = static_cast<uint16_t>(
                layer ? 0xFFE0 : 0x07FF);
            makeBc1Block(c0, c1,
                         layer ? 0x9C9C9C9Cu : 0xE4E4E4E4u, blk);
            putBlock(dbc.base, dbc.pitch, bx, by + layer * 2, 8, blk);
          }
      }
      writeDesc(0x900, dbc);
      pulseInvalidate();
      for (int l = 0; l < 2; l++) {
        layerI[l] = static_cast<uint32_t>(l);
        int x = l ? 6 : 1, y = l ? 5 : 2;
        std::memcpy(&u[l], &x, 4);
        std::memcpy(&v[l], &y, 4);
      }
      runModelCase("array BC1 TLD per layer", dbc, true, false, 0x3, u, v,
                   false, nullptr, nullptr, false, nullptr, nullptr,
                   nullptr, nullptr, layerI);
      for (int l = 0; l < 4; l++) {
        float fu = 0.15f + 0.2f * l, fv = 0.7f - 0.14f * l;
        std::memcpy(&u[l], &fu, 4);
        std::memcpy(&v[l], &fv, 4);
        layerF[l] = f2b(static_cast<float>(l & 1));
      }
      Desc dbcb = dbc;
      dbcb.filter = 1;
      writeDesc(0x900, dbcb);
      pulseInvalidate();
      runModelCase("array BC1 bilinear per layer", dbcb, false, true, 0xf,
                   u, v, false, nullptr, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, layerF);
    }

    // Loud array validation and deterministic out-of-range layer faults.
    Desc dz = da; dz.layerCount = 0;
    writeDesc(0x900, dz);
    pulseInvalidate();
    {
      float fu = 0.25f, fv = 0.75f;
      std::memcpy(&u[0], &fu, 4);
      std::memcpy(&v[0], &fv, 4);
      layerF[0] = f2b(0.0f);
    }
    Sample r0 = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       layerF);
    check(r0.fault && r0.code == 1, "array layer count 0 faults code 1");
    Desc d65 = da; d65.layerCount = 257;
    writeDesc(0x900, d65);
    pulseInvalidate();
    Sample r65 = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        layerF);
    check(r65.fault && r65.code == 1, "array layer count 257 faults code 1");
    Desc dn = da; dn.layerCount = 2; dn.flags = 0;
    writeDesc(0x900, dn);
    pulseInvalidate();
    Sample rn = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       layerF);
    check(rn.fault && rn.code == 1,
          "non-array descriptor with layer count faults code 1");
    writeDesc(0x900, da);
    pulseInvalidate();
    struct LayerBad { uint32_t bits; bool tld; const char *what; };
    uint32_t nanBits = 0x7fc00000u, infBits = 0x7f800000u;
    LayerBad lbads[] = {
        {f2b(4.0f), false, "sample layer 4 of 4 faults code 3"},
        {f2b(-1.0f), false, "sample layer -1 faults code 3"},
        {nanBits, false, "sample NaN layer faults code 3"},
        {infBits, false, "sample inf layer faults code 3"},
        {4u, true, "TLD layer 4 of 4 faults code 3"},
        {static_cast<uint32_t>(-1), true, "TLD layer -1 faults code 3"}};
    for (const LayerBad &b : lbads) {
      layerF[0] = b.bits;
      Sample r = runTmu(b.tld, 0x900, 0x1, u, v, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        layerF);
      check(r.fault && r.code == 3, b.what);
    }
  }


  // ------------------------------------------------------------------
  // G6.6k: bounded cube / cube-array sampling with the shared exact
  // direction mapping, face layers, seamless cross-face filtering and faults.
  // ------------------------------------------------------------------
  {
    const uint32_t kMask = 0xffff;
    uint32_t zF[32]{}, layerC[32]{}, refC[32]{}, lodC[32]{};
    uint32_t gdxuC[32]{}, gdxvC[32]{}, gdyuC[32]{}, gdyvC[32]{};
    struct Dir { float x, y, z; };
    const Dir dirs[16] = {
        {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f}, {0.0f, -1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f},
        {1.0f, 1.0f, 0.0f}, {1.0f, -1.0f, 0.0f},
        {-1.0f, 1.0f, 0.0f}, {-1.0f, -1.0f, 0.0f},
        {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, -1.0f},
        {1.0f, -1.0f, 1.0f}, {-1.0f, 1.0f, 1.0f},
        {0.5f, 0.5f, 0.25f}, {0.25f, 0.5f, 0.5f}};
    const float layerVals[16] = {
        0.0f, 1.0f, 0.49f, 0.5f, 1.49f, -0.5f, 0.75f, 1.0f,
        0.0f, 1.0f, 0.5f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f};
    const float lodsVals[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 0.25f, 1.75f,
        0.75f, 1.25f, 0.0f, 2.0f, 1.0f, 0.5f, 1.5f, 2.5f};
    for (int l = 0; l < 16; l++) {
      float x = dirs[l].x, y = dirs[l].y, z = dirs[l].z;
      std::memcpy(&u[l], &x, 4);
      std::memcpy(&v[l], &y, 4);
      zF[l] = f2b(z);
      layerC[l] = f2b(layerVals[l]);
      lodC[l] = f2b(lodsVals[l]);
      float ref = 0.1f + 0.05f * l;
      refC[l] = f2b(ref);
      gdxuC[l] = f2b((l & 1) ? 0.125f : 0.0f);
      gdxvC[l] = f2b((l & 2) ? 0.125f : 0.0625f);
      gdyuC[l] = f2b(0.0f);
      gdyvC[l] = f2b((l & 4) ? 0.25f : 0.0f);
    }

    Desc dc;
    dc.base = 0x70000; dc.width = 8; dc.height = 8; dc.pitch = 32;
    dc.mipCount = 3; dc.layerCount = 6;
    dc.flags = (1u << 27) | (15u << 23);
    for (uint32_t layer = 0; layer < 6; layer++) {
      for (uint32_t mip = 0; mip < 3; mip++) {
        Level l = levelOf(dc, mip, layer);
        for (uint32_t y = 0; y < l.h; y++)
          for (uint32_t x = 0; x < l.w; x++)
            putTexel(l.base, l.pitch, x, y,
                     static_cast<uint8_t>(17 + layer * 29 + mip * 11 +
                                          x * 7 + y * 5),
                     static_cast<uint8_t>(31 + layer * 17 + mip * 5 +
                                          x * 3 + y * 7),
                     static_cast<uint8_t>(47 + layer * 11 + mip * 19 +
                                          x * 9 + y * 2),
                     static_cast<uint8_t>(200 - layer * 13 - mip * 7));
      }
    }
    writeDesc(0x900, dc);
    pulseInvalidate();
    runModelCase("cube nearest six faces/edges/corners", dc, false, false,
                 kMask, u, v, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, layerC, zF);
    Desc dcl = dc;
    dcl.filter = 1;
    writeDesc(0x900, dcl);
    pulseInvalidate();
    runModelCase("cube seamless linear box seam", dcl, false, true,
                 kMask, u, v, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, layerC, zF);
    Desc dct = dc;
    dct.filter = 1; dct.flags = (1u << 27) | 2u | (15u << 23);
    writeDesc(0x900, dct);
    pulseInvalidate();
    runModelCase("cube TXL trilinear mip blend", dct, false, true, kMask,
                 u, v, true, lodC, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, layerC, zF);
    Desc dcga = dc;
    dcga.flags = (1u << 27) | (2u << 4) | (15u << 23);
    writeDesc(0x900, dcga);
    pulseInvalidate();
    runModelCase("cube TEX.GRAD aniso implicit LOD", dcga, false, false,
                 kMask, u, v, false, nullptr, nullptr, true, gdxuC, gdxvC,
                 gdyuC, gdyvC, layerC, zF);

    // Cube array: 2 cubes (12 face layers), layer = face + cubeIndex*6.
    Desc da2 = dc;
    da2.base = 0x74000; da2.layerCount = 12;
    da2.flags = (1u << 27) | (1u << 7) | (15u << 23);
    for (uint32_t layer = 0; layer < 12; layer++) {
      for (uint32_t mip = 0; mip < 3; mip++) {
        Level l = levelOf(da2, mip, layer);
        for (uint32_t y = 0; y < l.h; y++)
          for (uint32_t x = 0; x < l.w; x++)
            putTexel(l.base, l.pitch, x, y,
                     static_cast<uint8_t>(21 + layer * 13 + mip * 7 +
                                          x * 5 + y * 3),
                     static_cast<uint8_t>(180 - layer * 7 - mip * 3 +
                                          x * 2 + y * 5),
                     static_cast<uint8_t>(60 + layer * 9 + mip * 11 +
                                          x * 3 + y * 7),
                     static_cast<uint8_t>(240 - layer * 5 - mip * 2));
      }
    }
    writeDesc(0x900, da2);
    pulseInvalidate();
    runModelCase("cube array nearest two cubes", da2, false, false, kMask,
                 u, v, false, nullptr, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, layerC, zF);
    Desc da2l = da2;
    da2l.filter = 1;
    writeDesc(0x900, da2l);
    pulseInvalidate();
    runModelCase("cube array linear two cubes", da2l, false, true, kMask,
                 u, v, false, nullptr, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, layerC, zF);

    // Cube shadow explicit TEX compare (R8) nearest + linear PCF and BC1.
    Desc dd;
    dd.base = 0x78000; dd.width = 4; dd.height = 4; dd.pitch = 4;
    dd.mipCount = 1; dd.layerCount = 6;
    dd.flags = (1u << 27) | (1u << 6) | (3u << 16);
    dd.format = 12;
    for (uint32_t layer = 0; layer < 6; layer++) {
      Level l = levelOf(dd, 0, layer);
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++)
          mem[l.base + y * l.pitch + x] = static_cast<uint8_t>(
              (layer * 37 + x * 41 + y * 57 + 9) & 0xff);
    }
    writeDesc(0x900, dd);
    pulseInvalidate();
    runModelCase("cube R8 compare nearest", dd, false, false, kMask, u, v,
                 false, nullptr, refC, false, nullptr, nullptr, nullptr,
                 nullptr, layerC, zF);
    Desc ddl = dd;
    ddl.filter = 1;
    writeDesc(0x900, ddl);
    pulseInvalidate();
    runModelCase("cube R8 compare linear PCF", ddl, false, true, kMask, u,
                 v, false, nullptr, refC, false, nullptr, nullptr, nullptr,
                 nullptr, layerC, zF);

    Desc dbc;
    dbc.base = 0x7a000; dbc.width = 8; dbc.height = 8; dbc.pitch = 16;
    dbc.mipCount = 1; dbc.layerCount = 6;
    dbc.flags = 1u << 27; dbc.format = 4;
    uint8_t blk[8];
    for (uint32_t face = 0; face < 6; face++) {
      makeBc1Block(static_cast<uint16_t>((face & 1) ? 0x07E0 : 0xF800),
                   static_cast<uint16_t>((face & 2) ? 0xFFFF : 0x001F),
                   (face < 3) ? 0xE4E4E4E4u : 0x9C9C9C9Cu, blk);
      for (uint32_t by = 0; by < 2; by++)
        for (uint32_t bx = 0; bx < 2; bx++)
          putBlock(dbc.base, dbc.pitch, bx, by + face * 2, 8, blk);
    }
    dbc.filter = 1;
    writeDesc(0x900, dbc);
    pulseInvalidate();
    runModelCase("cube BC1 bilinear six faces", dbc, false, true, kMask, u,
                 v, false, nullptr, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, layerC, zF);

    Desc dint = dc;
    dint.base = 0x7c000; dint.width = 4; dint.height = 4; dint.pitch = 16;
    dint.mipCount = 1; dint.format = 2;
    dint.flags = 1u << 27;
    for (uint32_t layer = 0; layer < 6; layer++) {
      Level l = levelOf(dint, 0, layer);
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++)
          putTexel(l.base, l.pitch, x, y,
                   static_cast<uint8_t>(layer * 11 + x * 17 + 3),
                   static_cast<uint8_t>(200 - layer * 7 - y * 5),
                   static_cast<uint8_t>(30 + x * 13 + layer * 3),
                   static_cast<uint8_t>(250 - layer * 2));
    }
    writeDesc(0x900, dint);
    pulseInvalidate();
    runModelCase("cube RGBA8_UINT nearest six faces", dint, false, false,
                 kMask, u, v, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, layerC, zF);

    // Descriptor faults: TLD on cube, compare+TEX.GRAD on cube, bad layer
    // counts; deterministic code-3 zero/NaN direction and cube-index faults.
    Desc dc_bad = dc;
    dc_bad.layerCount = 0;
    writeDesc(0x900, dc_bad);
    pulseInvalidate();
    Sample rdc0 = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         layerC, zF);
    check(rdc0.fault && rdc0.code == 1, "cube layer count 0 faults code 1");
    dc_bad = dc; dc_bad.layerCount = 5;
    writeDesc(0x900, dc_bad);
    pulseInvalidate();
    Sample rdc5 = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         layerC, zF);
    check(rdc5.fault && rdc5.code == 1, "cube layer count 5 faults code 1");
    dc_bad = da2; dc_bad.layerCount = 7;
    writeDesc(0x900, dc_bad);
    pulseInvalidate();
    Sample rda7 = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         layerC, zF);
    check(rda7.fault && rda7.code == 1,
          "cube array layer count 7 faults code 1");
    // Bounded cube TLD gather taps (OpImageGather lowers to four TLD
    // fetches with tap selector 0..3 in ra+2).  Compare the four tap outputs
    // against the model over all 16 directions and cube/cube-array layouts.
    writeDesc(0x900, dc);
    pulseInvalidate();
    {
      uint32_t tmask = kMask;
      for (int tap = 0; tap < 4; ++tap) {
        uint32_t tapBits[32]{};
        for (int l = 0; l < 32; ++l) tapBits[l] = static_cast<uint32_t>(tap);
        runModelCase(tap == 0   ? "cube TLD gather tap 0 R"
                     : tap == 1 ? "cube TLD gather tap 1 G"
                     : tap == 2 ? "cube TLD gather tap 2 B"
                                : "cube TLD gather tap 3 A",
                     dc, true, false, tmask, u, v, false, tapBits, nullptr,
                     false, nullptr, nullptr, nullptr, nullptr, layerC, zF);
      }
    }
    writeDesc(0x900, da2);
    pulseInvalidate();
    {
      uint32_t cubeIdx[32]{};
      for (int l = 0; l < 16; ++l) cubeIdx[l] = (l & 1) ? 1u : 0u;
      uint32_t tapBits[32]{};
      for (int l = 0; l < 16; ++l) tapBits[l] = static_cast<uint32_t>(l & 3);
      runModelCase("cube array TLD gather taps two cubes", da2, true, false,
                   kMask, u, v, false, tapBits, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, cubeIdx, zF);
    }
    // D32 cube shadow raw-depth TLD taps (OpImageDrefGather path).
    {
      Desc dd32;
      dd32.base = 0x7e000; dd32.width = 4; dd32.height = 4; dd32.pitch = 16;
      dd32.mipCount = 1; dd32.layerCount = 6; dd32.format = 15;
      dd32.flags = (1u << 27) | (1u << 6) | (3u << 16);
      for (uint32_t layerI = 0; layerI < 6; layerI++)
        for (uint32_t yy = 0; yy < 4; yy++)
          for (uint32_t xx = 0; xx < 4; xx++)
            put32(dd32.base + layerI * 64 + yy * dd32.pitch + 4 * xx,
                  f2b((layerI + 1) * 0.05f + xx * 0.1f + yy * 0.07f));
      writeDesc(0x900, dd32);
      pulseInvalidate();
      uint32_t tapBits[32]{};
      for (int l = 0; l < 32; ++l) tapBits[l] = static_cast<uint32_t>(l & 3);
      runModelCase("cube D32 raw-depth TLD gather taps", dd32, true, false,
                   kMask, u, v, false, tapBits, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, layerC, zF);
      // Narrow cube shadow (D16) uses the same raw-depth TLD path and returns
      // the zero-extended halfword in channel 0.
      Desc du16;
      du16.base = 0x7f000; du16.width = 4; du16.height = 4; du16.pitch = 8;
      du16.mipCount = 1; du16.layerCount = 6; du16.format = 14;
      du16.flags = (1u << 27) | (1u << 6) | (3u << 16);
      for (uint32_t layerI = 0; layerI < 6; layerI++)
        for (uint32_t yy = 0; yy < 4; yy++)
          for (uint32_t xx = 0; xx < 4; xx++) {
            const uint16_t raw = static_cast<uint16_t>(
                1000 + layerI * 2000 + xx * 500 + yy * 300);
            const uint64_t p = du16.base + layerI * 32 +
                               yy * du16.pitch + 2 * xx;
            mem[p] = raw & 0xff; mem[p + 1] = raw >> 8;
          }
      writeDesc(0x900, du16);
      pulseInvalidate();
      runModelCase("cube D16 raw-depth TLD gather taps", du16, true, false,
                   kMask, u, v, false, tapBits, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, layerC, zF);
      // Invalid tap selector (5; 4 is the bounded integer fetch) faults
      // code 1.
      for (int l = 0; l < 32; ++l) tapBits[l] = 5u;
      Sample rbad = runTmu(true, 0x900, 0x1, u, v, 200000, false, tapBits,
                           nullptr, false, nullptr, nullptr, nullptr, nullptr,
                           layerC, zF);
      check(rbad.fault && rbad.code == 1,
            "cube TLD tap selector 5 faults code 1");
    }
    // Bounded cube/cube-array integer texel fetch (TLD selector 4):
    // ra+0/1 = signed (u,v), ra+2 = 4, ra+6 = flattened face/layer selector,
    // optional imm18 Lod via tldLod.  Covers float formats with mips and
    // cube-array layers, integer UINT/SINT, BC1 blocks and D32 raw depth.
    {
      uint32_t cfU[32]{}, cfV[32]{}, cfL[32]{}, cfMarker[32]{},
          cfLod[32]{}, cfZ[32]{};
      for (int l = 0; l < 32; ++l) {
        const uint32_t mip = static_cast<uint32_t>(l % 3);
        const int32_t w = static_cast<int32_t>(std::max(1u, 8u >> mip));
        cfU[l] = static_cast<uint32_t>((l * 3) % w);
        cfV[l] = static_cast<uint32_t>((l * 5) % w);
        cfL[l] = static_cast<uint32_t>(l % 6);
        cfMarker[l] = 4u;
        cfLod[l] = mip;
      }
      writeDesc(0x900, dc);
      pulseInvalidate();
      runModelCase("cube integer texel fetch faces/mips/Lod", dc, true,
                   false, kMask, cfU, cfV, false, cfMarker, nullptr, false,
                   nullptr, nullptr, nullptr, nullptr, nullptr, cfL, false,
                   nullptr, nullptr, cfLod);

      uint32_t cfL12[32]{};
      for (int l = 0; l < 32; ++l) {
        const uint32_t mip = static_cast<uint32_t>(l % 3);
        const int32_t w = static_cast<int32_t>(std::max(1u, 8u >> mip));
        cfU[l] = static_cast<uint32_t>((l * 7) % w);
        cfV[l] = static_cast<uint32_t>((l * 11) % w);
        cfL12[l] = static_cast<uint32_t>(l % 12);
        cfLod[l] = mip;
      }
      writeDesc(0x900, da2);
      pulseInvalidate();
      runModelCase("cube array integer texel fetch layers/mips/Lod", da2,
                   true, false, kMask, cfU, cfV, false, cfMarker, nullptr,
                   false, nullptr, nullptr, nullptr, nullptr, nullptr, cfL12,
                   false, nullptr, nullptr, cfLod);
      // Address selected layer/u/v at each mip exactly matches the model.
      {
        Sample fc = runTmu(true, 0x900, 0x1, cfU, cfV, 200000, false,
                           cfMarker, nullptr, false, nullptr, nullptr,
                           nullptr, nullptr, nullptr, cfL12, false, nullptr,
                           nullptr, cfLod);
        auto want = modelSample(da2, 3, false, cfU[0], cfV[0], cfMarker[0],
                                0, 0, 0, 0, 0, 0, cfL12[0], 0, 0, cfLod[0]);
        check(!fc.fault && fc.r[0] == want[0] && fc.g[0] == want[1] &&
                  fc.b[0] == want[2] && fc.a[0] == want[3],
              "cube array integer texel fetch exact lane");
      }

      // Integer UINT/SINT cube fetch returns raw words.
      uint32_t ciU[32]{}, ciV[32]{}, ciL[32]{}, ciMarker[32]{},
          ciZeros[32]{};
      for (int l = 0; l < 32; ++l) {
        ciU[l] = static_cast<uint32_t>(l & 3);
        ciV[l] = static_cast<uint32_t>((l >> 2) & 3);
        ciL[l] = static_cast<uint32_t>(l % 6);
        ciMarker[l] = 4u;
      }
      for (uint32_t fmt : {2u, 3u}) {
        Desc di = dint;
        di.format = fmt;
        writeDesc(0x900, di);
        pulseInvalidate();
        runModelCase(fmt == 2u ? "cube integer UINT texel fetch"
                               : "cube integer SINT texel fetch",
                     di, true, false, kMask, ciU, ciV, false, ciMarker,
                     nullptr, false, nullptr, nullptr, nullptr, nullptr,
                     nullptr, ciL, false, nullptr, nullptr, ciZeros);
      }

      // BC1 block cube fetch (nearest fetch ignores filtering).
      Desc dbf = dbc;
      dbf.filter = 0;
      writeDesc(0x900, dbf);
      pulseInvalidate();
      uint32_t cbfU[32]{}, cbfV[32]{}, cbfL[32]{}, cbfM[32]{};
      for (int l = 0; l < 32; ++l) {
        cbfU[l] = static_cast<uint32_t>(l & 7);
        cbfV[l] = static_cast<uint32_t>((l >> 3) & 7);
        cbfL[l] = static_cast<uint32_t>(l % 6);
        cbfM[l] = 4u;
      }
      runModelCase("cube BC1 integer texel fetch", dbf, true, false, kMask,
                   cbfU, cbfV, false, cbfM, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, nullptr, cbfL, false, nullptr,
                   nullptr, ciZeros);

      // D32 raw-depth cube fetch (compare-enabled descriptor).
      Desc dcf;
      dcf.base = 0x7e000; dcf.width = 4; dcf.height = 4; dcf.pitch = 16;
      dcf.mipCount = 1; dcf.layerCount = 6; dcf.format = 15;
      dcf.flags = (1u << 27) | (1u << 6) | (3u << 16);
      for (uint32_t layerI = 0; layerI < 6; layerI++)
        for (uint32_t yy = 0; yy < 4; yy++)
          for (uint32_t xx = 0; xx < 4; xx++)
            put32(dcf.base + layerI * 64 + yy * dcf.pitch + 4 * xx,
                  f2b((layerI + 1) * 0.05f + xx * 0.1f + yy * 0.07f));
      writeDesc(0x900, dcf);
      pulseInvalidate();
      uint32_t cdfU[32]{}, cdfV[32]{}, cdfL[32]{}, cdfM[32]{};
      for (int l = 0; l < 32; ++l) {
        cdfU[l] = static_cast<uint32_t>(l & 3);
        cdfV[l] = static_cast<uint32_t>((l >> 2) & 3);
        cdfL[l] = static_cast<uint32_t>(l % 6);
        cdfM[l] = 4u;
      }
      runModelCase("cube D32 raw-depth integer texel fetch", dcf, true,
                   false, kMask, cdfU, cdfV, false, cdfM, nullptr, false,
                   nullptr, nullptr, nullptr, nullptr, nullptr, cdfL, false,
                   nullptr, nullptr, ciZeros);

      // Loud coordinate faults: code 3 for layer/u/v/Lod bounds, code 1 for
      // selector values outside 0..4.
      writeDesc(0x900, dc);
      pulseInvalidate();
      uint32_t badU[32]{}, badV[32]{}, badL[32]{}, badM[32]{}, badLod[32]{};
      badM[0] = 4u;
      badU[0] = 0; badV[0] = 0; badL[0] = 6;  // layer 6 of 6
      Sample cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         nullptr, badL, false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 3,
            "cube fetch layer 6 of 6 faults code 3");
      badL[0] = 0xFFFFFFFFu;  // -1
      cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM, nullptr,
                  false, nullptr, nullptr, nullptr, nullptr, nullptr, badL,
                  false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 3,
            "cube fetch negative layer faults code 3");
      badL[0] = 0; badU[0] = 8; badV[0] = 0;
      cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM, nullptr,
                  false, nullptr, nullptr, nullptr, nullptr, nullptr, badL,
                  false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 3,
            "cube fetch u 8 of 8 faults code 3");
      badU[0] = 0; badV[0] = 8;
      cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM, nullptr,
                  false, nullptr, nullptr, nullptr, nullptr, nullptr, badL,
                  false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 3,
            "cube fetch v 8 of 8 faults code 3");
      badU[0] = 0xFFFFFFFFu; badV[0] = 0;
      cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM, nullptr,
                  false, nullptr, nullptr, nullptr, nullptr, nullptr, badL,
                  false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 3,
            "cube fetch negative u faults code 3");
      // Selected mip bounds: (2,0) is valid at mip1 (4x4) but not at mip2
      // (2x2).
      badU[0] = 2; badV[0] = 0; badL[0] = 0;
      badLod[0] = 3;  // outside 0..2
      cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM, nullptr,
                  false, nullptr, nullptr, nullptr, nullptr, nullptr, badL,
                  false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 3,
            "cube fetch Lod 3 of 3 faults code 3");
      badLod[0] = 2;
      cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM, nullptr,
                  false, nullptr, nullptr, nullptr, nullptr, nullptr, badL,
                  false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 3,
            "cube fetch u 2 out of mip2 width 2 faults code 3");
      badU[0] = 0; badLod[0] = 0; badM[0] = 5u;
      cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM, nullptr,
                  false, nullptr, nullptr, nullptr, nullptr, nullptr, badL,
                  false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 1,
            "cube fetch selector 5 faults code 1");
      badM[0] = 0xFFFFFFFFu;
      cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM, nullptr,
                  false, nullptr, nullptr, nullptr, nullptr, nullptr, badL,
                  false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 1,
            "cube fetch negative selector faults code 1");
      // Cube-array flattened layer 12 of 12 faults code 3.
      writeDesc(0x900, da2);
      pulseInvalidate();
      badM[0] = 4u; badL[0] = 12;
      cb = runTmu(true, 0x900, 0x1, badU, badV, 200000, false, badM, nullptr,
                  false, nullptr, nullptr, nullptr, nullptr, nullptr, badL,
                  false, nullptr, nullptr, badLod);
      check(cb.fault && cb.code == 3,
            "cube array fetch layer 12 of 12 faults code 3");
    }
    Desc dcg = dd;
    writeDesc(0x900, dcg);
    pulseInvalidate();
    Sample rdcg = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                         refC, true, u, v, u, v, layerC, zF);
    check(rdcg.fault && rdcg.code == 1,
          "legacy TEX.GRAD cube compare without rc faults code 1");
    writeDesc(0x900, dc);
    pulseInvalidate();
    uint32_t zzero[32]{};
    float zero3[3] = {0.0f, 0.0f, 0.0f};
    for (int l = 0; l < 3; l++) std::memcpy(&u[l], &zero3[l], 4);
    for (int l = 1; l < 3; l++) zzero[l] = 0;
    Sample rzero = runTmu(false, 0x900, 0x7, u, v, 200000, false, nullptr,
                          nullptr, false, nullptr, nullptr, nullptr, nullptr,
                          layerC, zzero);
    check(rzero.fault && rzero.code == 3, "cube zero direction faults code 3");
    writeDesc(0x900, da2);
    pulseInvalidate();
    float xa = 1.0f, ya = 0.0f, za = 0.0f;
    std::memcpy(&u[0], &xa, 4); std::memcpy(&v[0], &ya, 4);
    zF[0] = f2b(za);
    uint32_t badLayers[4] = {f2b(2.0f), f2b(-1.0f), 0x7fc00000u,
                             0x7f800000u};
    for (uint32_t b : badLayers) {
      layerC[0] = b;
      Sample rb = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         layerC, zF);
      check(rb.fault && rb.code == 3,
            "cube array out-of-range/NaN/inf index faults code 3");
    }
  }
  // ------------------------------------------------------------------
  // G6.6n: focused seamless cross-face cube filtering (edge, corner,
  // cube-array same-cube taps, trilinear/compare/TEX.GRAD and faults).
  // ------------------------------------------------------------------
  {
    const uint32_t kMask = 0xf;
    uint32_t su[32]{}, sv[32]{}, sz[32]{}, sl[32]{}, slod[32]{};
    uint32_t sgx[32]{}, sgy[32]{}, sref[32]{};
    uint32_t szero[32]{};
    const float dirs[4][3] = {{0.9f, 0.0f, 1.0f},
                              {0.9f, 0.9f, 1.0f},
                              {-0.9f, 0.0f, 1.0f},
                              {0.0f, 0.9f, 1.0f}};
    for (int l = 0; l < 32; l++) {
      const auto &dv = dirs[l & 3];
      su[l] = f2b(dv[0]); sv[l] = f2b(dv[1]); sz[l] = f2b(dv[2]);
      sl[l] = f2b(0.0f); slod[l] = f2b(0.5f);
      sgx[l] = f2b(0.125f); sgy[l] = f2b(0.0f);
      sref[l] = f2b(0.4f);
    }
    auto seamPx = [](uint32_t layer, uint32_t mip, uint32_t x, uint32_t y,
                     uint32_t c) -> uint8_t {
      return static_cast<uint8_t>(
          (13u + layer * 29u + mip * 17u + x * 11u + y * 7u + c * 41u) & 0xffu);
    };
    Desc ds;
    ds.base = 0x90000; ds.width = 4; ds.height = 4; ds.pitch = 16;
    ds.mipCount = 2; ds.layerCount = 6;
    ds.flags = (1u << 27) | (15u << 23);
    for (uint32_t layer = 0; layer < 6; layer++) {
      for (uint32_t mip = 0; mip < 2; mip++) {
        Level l = levelOf(ds, mip, layer);
        for (uint32_t y = 0; y < l.h; y++)
          for (uint32_t x = 0; x < l.w; x++)
            putTexel(l.base, l.pitch, x, y,
                     seamPx(layer, mip, x, y, 0),
                     seamPx(layer, mip, x, y, 1),
                     seamPx(layer, mip, x, y, 2),
                     seamPx(layer, mip, x, y, 3));
      }
    }
    Desc dsl = ds;
    dsl.filter = 1;
    writeDesc(0x900, dsl);
    pulseInvalidate();
    runModelCase("cube seamless linear edges/corners", dsl, false, true,
                 kMask, su, sv, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, sl, sz);
    auto blendSeam = [](uint8_t p00, uint8_t p10, uint8_t p01, uint8_t p11,
                        uint32_t txv, uint32_t tyv) -> uint8_t {
      const int64_t invx = 65536 - txv, invy = 65536 - tyv;
      const int64_t h0 = static_cast<int64_t>(p00) * invx +
                         static_cast<int64_t>(p10) * txv;
      const int64_t h1 = static_cast<int64_t>(p01) * invx +
                         static_cast<int64_t>(p11) * txv;
      const uint64_t v = static_cast<uint64_t>(h0) * invy +
                         static_cast<uint64_t>(h1) * tyv;
      return static_cast<uint8_t>((v + (1ull << 31)) >> 32);
    };
    auto checkRgba = [&](const char *what, const Sample &got, uint32_t lane,
                         uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
      check(!got.fault &&
                got.r[lane] == f2b(r / 255.0f) &&
                got.g[lane] == f2b(g / 255.0f) &&
                got.b[lane] == f2b(b / 255.0f) &&
                got.a[lane] == f2b(a / 255.0f), what);
    };
    // Explicit expected blends pin the +Z right-edge and corner tap mapping.
    Sample se = runTmu(false, 0x900, kMask, su, sv, 200000, false, nullptr,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       sl, sz);
    uint8_t er[4], ec[4];
    for (uint32_t c = 0; c < 4; c++) {
      er[c] = blendSeam(seamPx(4, 0, 3, 1, c),
                        seamPx(0, 0, 0, 1, c),
                        seamPx(4, 0, 3, 2, c),
                        seamPx(0, 0, 0, 2, c),
                        19660, 32768);
      ec[c] = blendSeam(seamPx(2, 0, 3, 3, c),
                        seamPx(2, 0, 3, 3, c),
                        seamPx(4, 0, 3, 0, c),
                        seamPx(0, 0, 0, 0, c),
                        19660, 45876);
    }
    checkRgba("cube seamless edge blend exact", se, 0, er[0], er[1], er[2],
              er[3]);
    checkRgba("cube seamless corner blend exact", se, 1, ec[0], ec[1],
              ec[2], ec[3]);

    // Cube array: cube index 1 keeps taps inside cube 1 (layers 6..11).
    Desc da;
    da.base = 0x94000; da.width = 4; da.height = 4; da.pitch = 16;
    da.mipCount = 1; da.layerCount = 12;
    da.flags = (1u << 27) | (1u << 7) | (15u << 23);
    for (uint32_t layer = 0; layer < 12; layer++) {
      Level l = levelOf(da, 0, layer);
      for (uint32_t y = 0; y < l.h; y++)
        for (uint32_t x = 0; x < l.w; x++)
          putTexel(l.base, l.pitch, x, y,
                   seamPx(layer, 0, x, y, 0),
                   seamPx(layer, 0, x, y, 1),
                   seamPx(layer, 0, x, y, 2),
                   seamPx(layer, 0, x, y, 3));
    }
    Desc dal = da;
    dal.filter = 1;
    writeDesc(0x900, dal);
    pulseInvalidate();
    for (int l = 0; l < 32; l++) sl[l] = f2b(1.0f);
    runModelCase("cube array seamless linear same cube", dal, false, true,
                 kMask, su, sv, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, sl, sz);
    Sample sa = runTmu(false, 0x900, kMask, su, sv, 200000, false, nullptr,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       sl, sz);
    uint8_t ar[4];
    for (uint32_t c = 0; c < 4; c++)
      ar[c] = blendSeam(seamPx(10, 0, 3, 1, c), seamPx(6, 0, 0, 1, c),
                        seamPx(10, 0, 3, 2, c), seamPx(6, 0, 0, 2, c),
                        19660, 32768);
    checkRgba("cube array seamless edge exact same cube", sa, 0, ar[0],
              ar[1], ar[2], ar[3]);

    // Trilinear TXL at LOD 0.5 blends mip 0 and mip 1, both seamless.
    Desc dtx = ds;
    dtx.filter = 1;
    dtx.flags = (1u << 27) | 2u | (15u << 23);
    writeDesc(0x900, dtx);
    pulseInvalidate();
    for (int l = 0; l < 32; l++) sl[l] = f2b(0.0f);
    runModelCase("cube seamless TXL trilinear edges/corners", dtx, false,
                 true, kMask, su, sv, true, slod, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, sl, sz);
    Sample st = runTmu(false, 0x900, kMask, su, sv, 200000, true, slod,
                       nullptr, false, nullptr, nullptr, nullptr, nullptr,
                       sl, sz);
    uint8_t tr[4];
    for (uint32_t c = 0; c < 4; c++) {
      const uint8_t b0 = blendSeam(seamPx(4, 0, 3, 1, c),
                                   seamPx(0, 0, 0, 1, c),
                                   seamPx(4, 0, 3, 2, c),
                                   seamPx(0, 0, 0, 2, c), 19660, 32768);
      const uint8_t b1 = blendSeam(seamPx(4, 1, 1, 0, c),
                                   seamPx(0, 1, 0, 0, c),
                                   seamPx(4, 1, 1, 1, c),
                                   seamPx(0, 1, 0, 1, c), 26214, 32768);
      tr[c] = static_cast<uint8_t>(
          (b0 * 32768ull + b1 * 32768ull + 32768ull) >> 16);
    }
    checkRgba("cube seamless trilinear edge exact", st, 0, tr[0], tr[1],
              tr[2], tr[3]);

    // TEX.GRAD anisotropy with off-face taps follows the same mapping.
    Desc dan = dtx;
    dan.filter = 0;
    dan.flags = (1u << 27) | (2u << 4) | (15u << 23);
    writeDesc(0x900, dan);
    pulseInvalidate();
    runModelCase("cube seamless TEX.GRAD aniso edges", dan, false, false,
                 kMask, su, sv, false, nullptr, nullptr, true, sgx, szero,
                 szero, sgy, sl, sz);

    // Cross-face shadow compare (R8, linear 2x2 PCF) at the +Z right edge.
    Desc dcm;
    dcm.base = 0x98000; dcm.width = 4; dcm.height = 4; dcm.pitch = 4;
    dcm.mipCount = 1; dcm.layerCount = 6; dcm.format = 12; dcm.filter = 1;
    dcm.flags = (1u << 27) | (1u << 6) | (3u << 16) | (15u << 23);
    auto seamDepth = [](uint32_t layer, uint32_t x, uint32_t y) -> uint8_t {
      return static_cast<uint8_t>((20u + layer * 33u + x * 19u + y * 41u) &
                                  0xffu);
    };
    for (uint32_t layer = 0; layer < 6; layer++) {
      Level l = levelOf(dcm, 0, layer);
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++)
          mem[l.base + y * l.pitch + x] = seamDepth(layer, x, y);
    }
    writeDesc(0x900, dcm);
    pulseInvalidate();
    for (int l = 0; l < 32; l++) sl[l] = f2b(0.0f);
    runModelCase("cube seamless R8 compare linear PCF", dcm, false, true,
                 kMask, su, sv, false, nullptr, sref, false, nullptr, nullptr,
                 nullptr, nullptr, sl, sz);
    const uint32_t refi = ref_unorm(sref[0], 255u);
    auto cbit = [&](uint32_t layer, uint32_t x, uint32_t y) -> uint8_t {
      return refi <= seamDepth(layer, x, y) ? 255u : 0u;
    };
    uint8_t cr[4];
    for (uint32_t c = 0; c < 4; c++) {
      cr[c] = blendSeam(cbit(4, 3, 1), cbit(0, 0, 1), cbit(4, 3, 2),
                        cbit(0, 0, 2), 19660, 32768);
    }
    Sample scmp = runTmu(false, 0x900, 0x1, su, sv, 200000, false, nullptr,
                         sref, false, nullptr, nullptr, nullptr, nullptr, sl,
                         sz);
    checkRgba("cube seamless compare edge exact", scmp, 0, cr[0], cr[1],
              cr[2], cr[3]);

    // Negative/fault cases: non-square cube faces and compare+anisotropy.
    Desc dns = dsl;
    dns.height = 8;
    writeDesc(0x900, dns);
    pulseInvalidate();
    Sample rns = runTmu(false, 0x900, 0x1, su, sv, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        sl, sz);
    check(rns.fault && rns.code == 1,
          "non-square cube descriptor faults code 1");
    Desc dca = dcm;
    dca.flags = (1u << 27) | (1u << 6) | (1u << 4) | (3u << 16) |
                (15u << 23);
    writeDesc(0x900, dca);
    pulseInvalidate();
    Sample rca = runTmu(false, 0x900, 0x1, su, sv, 200000, false, nullptr,
                        sref, false, nullptr, nullptr, nullptr, nullptr, sl,
                        sz);
    check(!rca.fault, "cube compare with anisotropy accepted");

    // VK_EXT_non_seamless_cube_map (flag bit 29): taps stay on the selected
    // face and apply sampler U/V address modes within that face.
    Desc dnsn = ds;
    dnsn.flags |= (1u << 29);
    dnsn.wrapU = 0; dnsn.wrapV = 0;
    writeDesc(0x900, dnsn);
    pulseInvalidate();
    runModelCase("cube non-seamless nearest clamp edges", dnsn, false, false,
                 kMask, su, sv, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, sl, sz);
    Desc dnsl = dsl;
    dnsl.flags |= (1u << 29);
    dnsl.wrapU = 0; dnsl.wrapV = 0;
    writeDesc(0x900, dnsl);
    pulseInvalidate();
    runModelCase("cube non-seamless linear clamp edges", dnsl, false, true,
                 kMask, su, sv, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, sl, sz);
    Desc dnsr = dnsl;
    dnsr.wrapU = 1; dnsr.wrapV = 1;
    writeDesc(0x900, dnsr);
    pulseInvalidate();
    runModelCase("cube non-seamless linear repeat edges", dnsr, false, true,
                 kMask, su, sv, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, sl, sz);
    Desc dnsb = dnsl;
    dnsb.wrapU = 3; dnsb.wrapV = 3; dnsb.flags |= (2u << 2);
    writeDesc(0x900, dnsb);
    pulseInvalidate();
    runModelCase("cube non-seamless linear border edges", dnsb, false, true,
                 kMask, su, sv, false, nullptr, nullptr, false, nullptr,
                 nullptr, nullptr, nullptr, sl, sz);
    Desc dnst = dtx;
    dnst.flags |= (1u << 29);
    writeDesc(0x900, dnst);
    pulseInvalidate();
    runModelCase("cube non-seamless TXL trilinear edges", dnst, false, true,
                 kMask, su, sv, true, slod, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, sl, sz);
    Desc dnsg = dtx;
    dnsg.filter = 0;
    dnsg.flags = (1u << 27) | (1u << 29) | (2u << 4) | (15u << 23);
    writeDesc(0x900, dnsg);
    pulseInvalidate();
    runModelCase("cube non-seamless TEX.GRAD aniso edges", dnsg, false, false,
                 kMask, su, sv, false, nullptr, nullptr, true, sgx, szero,
                 szero, sgy, sl, sz);
    Desc dnscmp = dcm;
    dnscmp.flags |= (1u << 29);
    writeDesc(0x900, dnscmp);
    pulseInvalidate();
    runModelCase("cube non-seamless R8 compare linear PCF", dnscmp, false,
                 true, kMask, su, sv, false, nullptr, sref, false, nullptr,
                 nullptr, nullptr, nullptr, sl, sz);
    {
      uint32_t tapBits[32]{};
      for (int l = 0; l < 32; ++l) tapBits[l] = static_cast<uint32_t>(l & 3);
      Desc dns_tld = ds;
      dns_tld.flags = (1u << 27) | (1u << 29) | (15u << 23);
      writeDesc(0x900, dns_tld);
      pulseInvalidate();
      runModelCase("cube non-seamless TLD gather clamp", dns_tld, true,
                   false, kMask, su, sv, false, tapBits, nullptr, false,
                   nullptr, nullptr, nullptr, nullptr, sl, sz);
      dns_tld.wrapU = 1; dns_tld.wrapV = 1;
      writeDesc(0x900, dns_tld);
      pulseInvalidate();
      runModelCase("cube non-seamless TLD gather repeat", dns_tld, true,
                   false, kMask, su, sv, false, tapBits, nullptr, false,
                   nullptr, nullptr, nullptr, nullptr, sl, sz);
      dns_tld.wrapU = 3; dns_tld.wrapV = 3; dns_tld.flags |= (2u << 2);
      writeDesc(0x900, dns_tld);
      pulseInvalidate();
      runModelCase("cube non-seamless TLD gather border", dns_tld, true,
                   false, kMask, su, sv, false, tapBits, nullptr, false,
                   nullptr, nullptr, nullptr, nullptr, sl, sz);
    }
    // Reserved bit 29 on a non-cube non-volume descriptor faults code 1.
    Desc dns_bad = dsl;
    dns_bad.layerCount = 0;
    dns_bad.flags = (1u << 29) | (15u << 23);
    writeDesc(0x900, dns_bad);
    pulseInvalidate();
    Sample rbns = runTmu(false, 0x900, 0x1, su, sv, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         sl, sz);
    check(rbns.fault && rbns.code == 1,
          "non-seamless cube flag on non-cube descriptor faults code 1");
  }
  // ------------------------------------------------------------------
  // G6.6o: implicit-LOD cube / cube-array shadow compare (TEX.CUBE opcode 9
  // encoding: direction x/y/z + gradients + reference register).
  // ------------------------------------------------------------------
  {
    const uint32_t kMask = 0xf;
    uint32_t cu[32]{}, cv[32]{}, cz[32]{}, cl[32]{}, cref[32]{};
    uint32_t cgx[32]{};
    const float dirs[4][3] = {{0.9f, 0.0f, 1.0f},
                              {0.9f, 0.9f, 1.0f},
                              {-0.9f, 0.0f, 1.0f},
                              {0.0f, 0.9f, 1.0f}};
    for (int l = 0; l < 32; l++) {
      const auto &dv = dirs[l & 3];
      cu[l] = f2b(dv[0]); cv[l] = f2b(dv[1]); cz[l] = f2b(dv[2]);
      cl[l] = f2b(0.0f); cref[l] = f2b(0.25f + 0.1f * (l & 3));
      cgx[l] = f2b(0.0625f);
    }
    auto seamDepth = [](uint32_t layer, uint32_t mip, uint32_t x,
                        uint32_t y) -> uint8_t {
      return static_cast<uint8_t>((17u + layer * 37u + mip * 23u +
                                   x * 19u + y * 41u) & 0xffu);
    };
    Desc dc;
    dc.base = 0xa0000; dc.width = 4; dc.height = 4; dc.pitch = 4;
    dc.mipCount = 2; dc.layerCount = 6; dc.format = 12;
    dc.flags = (1u << 27) | (1u << 6) | (3u << 16) | (15u << 23);
    for (uint32_t layer = 0; layer < 6; layer++) {
      for (uint32_t mip = 0; mip < 2; mip++) {
        Level l = levelOf(dc, mip, layer);
        for (uint32_t y = 0; y < l.h; y++)
          for (uint32_t x = 0; x < l.w; x++)
            mem[l.base + y * l.pitch + x] = seamDepth(layer, mip, x, y);
      }
    }
    writeDesc(0x900, dc);
    pulseInvalidate();
    runModelCase("cube implicit-LOD compare nearest", dc, false, false,
                 kMask, cu, cv, false, nullptr, cref, true, cgx, nullptr,
                 nullptr, nullptr, cl, cz, true);
    Desc dcl = dc; dcl.filter = 1;  // seamless bilinear compare taps
    writeDesc(0x900, dcl);
    pulseInvalidate();
    runModelCase("cube seamless implicit-LOD compare linear", dcl, false,
                 true, kMask, cu, cv, false, nullptr, cref, true, cgx,
                 nullptr, nullptr, nullptr, cl, cz, true);
    // Cube array implicit-LOD compare with cube index 1.
    Desc da2 = dc;
    da2.base = 0xa4000; da2.layerCount = 12; da2.filter = 1;
    da2.flags = (1u << 27) | (1u << 7) | (1u << 6) | (3u << 16) |
                (15u << 23);
    for (uint32_t layer = 0; layer < 12; layer++) {
      for (uint32_t mip = 0; mip < 2; mip++) {
        Level l = levelOf(da2, mip, layer);
        for (uint32_t y = 0; y < l.h; y++)
          for (uint32_t x = 0; x < l.w; x++)
            mem[l.base + y * l.pitch + x] = seamDepth(layer, mip, x, y);
      }
    }
    for (int l = 0; l < 32; l++) cl[l] = f2b(1.0f);
    writeDesc(0x900, da2);
    pulseInvalidate();
    runModelCase("cube array implicit-LOD compare linear", da2, false, true,
                 kMask, cu, cv, false, nullptr, cref, true, cgx, nullptr,
                 nullptr, nullptr, cl, cz, true);
    // Negative: TEX.CUBE on a non-cube descriptor faults code 1, and the
    // legacy TEX.GRAD (opcode 6) cube compare form without the reference
    // register faults code 1.
    Desc d2d = dc;
    d2d.width = 4; d2d.height = 4; d2d.pitch = 4; d2d.layerCount = 0;
    d2d.flags = (1u << 6) | (3u << 16);
    writeDesc(0x900, d2d);
    pulseInvalidate();
    Sample rbad = runTmu(false, 0x900, 0x1, cu, cv, 200000, false, nullptr,
                         cref, true, cgx, nullptr, nullptr, nullptr, cl, cz,
                         true);
    check(rbad.fault && rbad.code == 1,
          "TEX.CUBE on non-cube descriptor faults code 1");
    writeDesc(0x900, dc);
    pulseInvalidate();
    Sample rold = runTmu(false, 0x900, 0x1, cu, cv, 200000, false, nullptr,
                         cref, true, cgx, nullptr, nullptr, nullptr, cl, cz,
                         false);
    check(rold.fault && rold.code == 1,
          "legacy TEX.GRAD cube compare encoding faults code 1");
    Desc dca = dcl;
    dca.flags = (1u << 27) | (1u << 6) | (1u << 4) | (3u << 16) |
                (15u << 23);
    writeDesc(0x900, dca);
    pulseInvalidate();
    Sample rca = runTmu(false, 0x900, 0x1, cu, cv, 200000, false, nullptr,
                        cref, true, cgx, nullptr, nullptr, nullptr, cl, cz,
                        true);
    check(!rca.fault,
          "cube implicit-LOD compare with anisotropy accepted");
  }
  // ------------------------------------------------------------------
  // G6.6q: cube / cube-array explicit-Lod shadow compare through TEX.CUBE
  // (synthesized isotropic LOD footprint in ra+2..ra+5, reference in rc).
  // Covers per-lane Lod 0/1/2, nearest/linear PCF, trilinear mip and
  // anisotropy descriptors, cube-array layers, and exact mip selection.
  // ------------------------------------------------------------------
  {
    const uint32_t kMask = 0x3f;
    uint32_t cu[32]{}, cv[32]{}, cz[32]{}, cl[32]{}, cref[32]{};
    uint32_t cgx[32]{}, cgy[32]{}, cgzero[32]{};
    const float dirs[16][3] = {
        {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f}, {0.0f, -1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f},
        {1.0f, 1.0f, 0.0f}, {1.0f, -1.0f, 0.0f},
        {-1.0f, 1.0f, 0.0f}, {-1.0f, -1.0f, 0.0f},
        {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, -1.0f},
        {1.0f, -1.0f, 1.0f}, {-1.0f, 1.0f, 1.0f},
        {0.5f, 0.5f, 0.25f}, {0.25f, 0.5f, 0.5f}};
    auto cubeDepth = [](uint32_t layer, uint32_t mip, uint32_t x,
                        uint32_t y) -> uint8_t {
      return static_cast<uint8_t>(
          (17u + layer * 43u + mip * 67u + x * 17u + y * 31u) & 0xffu);
    };
    Desc dc;
    dc.base = 0xb0000; dc.width = 8; dc.height = 8; dc.pitch = 8;
    dc.mipCount = 3; dc.layerCount = 6; dc.format = 12;
    dc.flags = (1u << 27) | (1u << 6) | (3u << 16) | (15u << 23);
    for (uint32_t layer = 0; layer < 6; layer++)
      for (uint32_t mip = 0; mip < 3; mip++) {
        Level l = levelOf(dc, mip, layer);
        for (uint32_t y = 0; y < l.h; y++)
          for (uint32_t x = 0; x < l.w; x++)
            mem[l.base + y * l.pitch + x] = cubeDepth(layer, mip, x, y);
      }
    for (int l = 0; l < 32; l++) {
      const auto &dv = dirs[l & 15];
      const uint32_t mip = static_cast<uint32_t>(l % 3);
      const float rho = static_cast<float>(1u << mip);
      cu[l] = f2b(dv[0]); cv[l] = f2b(dv[1]); cz[l] = f2b(dv[2]);
      cl[l] = f2b(0.0f);
      cref[l] = f2b((l % 3 == 0) ? 0.25f : (l % 3 == 1 ? 0.5f : 0.75f));
      cgx[l] = f2b(rho / 8.0f);   // ra+2 (ddx_u): target_rho / width
      cgy[l] = f2b(rho / 8.0f);   // ra+5 (ddy_v): target_rho / height
    }
    // gdx = ra+2, gdxv = ra+3, gdyu = ra+4, gdyv = ra+5.
    // Reuse cgx for ra+2/ra+5 and the zero array for the off-diagonal terms.
    writeDesc(0x900, dc);
    pulseInvalidate();
    runModelCase("cube explicit-Lod compare nearest", dc, false, false,
                 kMask, cu, cv, false, nullptr, cref, true, cgx, cgzero,
                 cgzero, cgy, cl, cz, true);
    Desc dcl = dc;
    dcl.filter = 1;
    writeDesc(0x900, dcl);
    pulseInvalidate();
    runModelCase("cube explicit-Lod compare linear PCF", dcl, false, true,
                 kMask, cu, cv, false, nullptr, cref, true, cgx, cgzero,
                 cgzero, cgy, cl, cz, true);
    Desc dct = dcl;
    dct.flags |= 2u;  // trilinear mip descriptor
    writeDesc(0x900, dct);
    pulseInvalidate();
    runModelCase("cube explicit-Lod compare trilinear", dct, false, true,
                 kMask, cu, cv, false, nullptr, cref, true, cgx, cgzero,
                 cgzero, cgy, cl, cz, true);
    Desc dca = dcl;
    dca.flags |= (3u << 4);  // 8x anisotropy with isotropic footprint
    writeDesc(0x900, dca);
    pulseInvalidate();
    runModelCase("cube explicit-Lod compare aniso linear", dca, false, true,
                 kMask, cu, cv, false, nullptr, cref, true, cgx, cgzero,
                 cgzero, cgy, cl, cz, true);

    // Cube array: 2 cubes (12 face layers), F32 cube index 0/1 in ra+7.
    Desc da;
    da.base = 0xb2000; da.width = 8; da.height = 8; da.pitch = 8;
    da.mipCount = 3; da.layerCount = 12; da.format = 12;
    da.filter = 1;
    da.flags = (1u << 27) | (1u << 7) | (1u << 6) | (3u << 16) |
               (15u << 23);
    for (uint32_t layer = 0; layer < 12; layer++)
      for (uint32_t mip = 0; mip < 3; mip++) {
        Level l = levelOf(da, mip, layer);
        for (uint32_t y = 0; y < l.h; y++)
          for (uint32_t x = 0; x < l.w; x++)
            mem[l.base + y * l.pitch + x] = cubeDepth(layer, mip, x, y);
      }
    for (int l = 0; l < 32; l++) cl[l] = f2b((l & 1) ? 1.0f : 0.0f);
    writeDesc(0x900, da);
    pulseInvalidate();
    runModelCase("cube array explicit-Lod compare linear", da, false, true,
                 kMask, cu, cv, false, nullptr, cref, true, cgx, cgzero,
                 cgzero, cgy, cl, cz, true);
    Desc dat = da;
    dat.flags |= 2u;
    writeDesc(0x900, dat);
    pulseInvalidate();
    runModelCase("cube array explicit-Lod compare trilinear", dat, false,
                 true, kMask, cu, cv, false, nullptr, cref, true, cgx,
                 cgzero, cgzero, cgy, cl, cz, true);

    // Independent exact check: uniform depth per mip makes the compare result
    // depend only on the selected mip level (mip0=40 fail, mip1=140 pass,
    // mip2=240 pass for LEQUAL against ref 0.5 => 128).
    {
      Desc du = dc;
      du.base = 0xb4000;
      for (uint32_t layer = 0; layer < 6; layer++)
        for (uint32_t mip = 0; mip < 3; mip++) {
          Level l = levelOf(du, mip, layer);
          const uint8_t val = (mip == 0) ? 40u : (mip == 1 ? 140u : 240u);
          std::memset(&mem[l.base], val, l.pitch * l.h);
        }
      writeDesc(0x900, du);
      pulseInvalidate();
      uint32_t su[32]{}, sv[32]{}, sz[32]{}, sl[32]{}, sref[32]{};
      uint32_t sgx[32]{}, sgy[32]{};
      for (int l = 0; l < 32; l++) {
        su[l] = f2b(1.0f);
        sv[l] = f2b(0.0f);
        sz[l] = f2b(0.0f);
        sl[l] = f2b(0.0f);
        sref[l] = f2b(0.5f);
        const uint32_t mip = static_cast<uint32_t>(l % 3);
        sgx[l] = f2b(static_cast<float>(1u << mip) / 8.0f);
        sgy[l] = f2b(static_cast<float>(1u << mip) / 8.0f);
      }
      Sample got = runTmu(false, 0x900, kMask, su, sv, 200000, false,
                          nullptr, sref, true, sgx, cgzero, cgzero, sgy,
                          sl, sz, true);
      check(!got.fault, "cube explicit-Lod exact mip dispatch");
      bool exact = true;
      for (int l = 0; l < 32; l++) {
        if (!(kMask & (1u << l))) continue;
        const uint32_t mip = static_cast<uint32_t>(l % 3);
        const uint32_t want = f2b(mip == 0 ? 0.0f : 1.0f);
        if (got.r[l] != want || got.g[l] != want || got.b[l] != want ||
            got.a[l] != want) {
          if (exact)
            std::printf("FAIL cube explicit-Lod exact lane %d mip %u: "
                        "got (%08x %08x %08x %08x) want %08x\n",
                        l, mip, got.r[l], got.g[l], got.b[l], got.a[l],
                        want);
          exact = false;
        }
      }
      check(exact, "cube explicit-Lod selects mip 0/1/2 exactly");
    }
  }
  // ------------------------------------------------------------------
  // G6.6l: bounded 3D/volume sampling (flag bit 28, depth in MIP_COUNT high
  // 16 bits, W in ra+7, W address mode in flags bits 29..30).
  // ------------------------------------------------------------------
  {
    const uint32_t kMask = 0xff;
    Desc dv;
    dv.base = 0x80000; dv.width = 8; dv.height = 8; dv.pitch = 32;
    dv.mipCount = 3; dv.layerCount = 4;
    dv.flags = (1u << 28) | (15u << 23);
    for (uint32_t mip = 0; mip < 3; mip++) {
      Level l = levelOf(dv, mip, 0);
      for (uint32_t z = 0; z < l.d; z++)
        for (uint32_t y = 0; y < l.h; y++)
          for (uint32_t x = 0; x < l.w; x++)
            putTexel(l.base + z * l.slice, l.pitch, x, y,
                     static_cast<uint8_t>(15 + z * 53 + mip * 17 +
                                          x * 7 + y * 3),
                     static_cast<uint8_t>(210 - z * 29 - mip * 9 -
                                          x * 5 + y * 11),
                     static_cast<uint8_t>(40 + z * 19 + mip * 23 +
                                          x * 13 + y * 2),
                     static_cast<uint8_t>(255 - z * 25 - mip * 10));
    }
    uint32_t wF[32]{};
    float us[8] = {0.13f, 0.37f, 0.61f, 0.84f,
                   0.22f, 0.48f, 0.71f, 0.93f};
    float vs[8] = {0.67f, 0.29f, 0.53f, 0.11f,
                   0.72f, 0.39f, 0.81f, 0.24f};
    float ws[8] = {0.0f, 0.24f, 0.25f, 0.49f,
                   0.51f, 0.75f, 0.99f, 1.0f};
    for (int l = 0; l < 8; l++) {
      std::memcpy(&u[l], &us[l], 4);
      std::memcpy(&v[l], &vs[l], 4);
      wF[l] = f2b(ws[l]);
    }
    writeDesc(0x900, dv);
    pulseInvalidate();
    runModelCase("volume nearest clamp z slices", dv, false, false, kMask,
                 u, v, false, nullptr, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, wF);
    Desc dvl = dv;
    dvl.filter = 1;
    writeDesc(0x900, dvl);
    pulseInvalidate();
    runModelCase("volume trilinear U/V/W", dvl, false, true, kMask, u, v,
                 false, nullptr, nullptr, false, nullptr, nullptr, nullptr,
                 nullptr, wF);

    // Mip selection halves depth: level 0 depth 4, level 1 depth 2,
    // level 2 depth 1.  Explicit TXL and implicit TEX.GRAD.
    uint32_t lodV[32]{};
    float lv[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 0.25f, 1.75f};
    for (int l = 0; l < 8; l++) lodV[l] = f2b(lv[l]);
    Desc dvt = dv;
    dvt.filter = 1;
    dvt.flags = (1u << 28) | 2u | (15u << 23);
    writeDesc(0x900, dvt);
    pulseInvalidate();
    runModelCase("volume TXL trilinear mip depth halving", dvt, false, true,
                 kMask, u, v, true, lodV, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, wF);

    uint32_t gdxu[32]{}, gdyv[32]{};
    float gm[8] = {0.0625f, 0.125f, 0.1875f, 0.25f,
                   0.375f, 0.5f, 0.75f, 1.0f};
    for (int l = 0; l < 8; l++) {
      gdxu[l] = f2b(gm[l]);
      gdyv[l] = f2b(gm[(l + 3) & 7]);
    }
    runModelCase("volume TEX.GRAD implicit LOD mip halving", dvt, false,
                 true, kMask, u, v, false, nullptr, nullptr, true, gdxu,
                 nullptr, nullptr, gdyv, wF);
    // W-only derivatives must contribute to the non-anisotropic 3D LOD
    // footprint (previously only the U/V derivatives selected the mip).
    uint32_t gdxw[32]{}, gdyw[32]{};
    for (int l = 0; l < 8; l++) {
      gdxw[l] = f2b(gm[l] * 8.0f);   // scaled by depth 4-8 -> >= mip 2
      gdyw[l] = 0;
    }
    runModelCase("volume TEX.GRAD W-gradient implicit LOD", dvt, false,
                 true, kMask, u, v, false, nullptr, nullptr, true, nullptr,
                 nullptr, nullptr, nullptr, wF, nullptr, false, gdxw, gdyw);

    // W repeat/mirror/border address modes.
    Desc dvr = dvl;
    dvr.flags = (1u << 28) | (1u << 29) | (15u << 23);
    writeDesc(0x900, dvr);
    pulseInvalidate();
    float wr[8] = {-0.25f, 1.25f, 0.5f, 2.75f,
                   -1.75f, 3.5f, 0.125f, 1.875f};
    for (int l = 0; l < 8; l++) wF[l] = f2b(wr[l]);
    runModelCase("volume linear W repeat", dvr, false, true, kMask, u, v,
                 false, nullptr, nullptr, false, nullptr, nullptr, nullptr,
                 nullptr, wF);

    Desc dvm = dvl;
    dvm.flags = (1u << 28) | (2u << 29) | (15u << 23);
    writeDesc(0x900, dvm);
    pulseInvalidate();
    runModelCase("volume linear W mirror", dvm, false, true, kMask, u, v,
                 false, nullptr, nullptr, false, nullptr, nullptr, nullptr,
                 nullptr, wF);

    Desc dvmc = dvl;
    dvmc.flags = (1u << 28) | (1u << 31) | (2u << 29) | (15u << 23);
    writeDesc(0x900, dvmc);
    pulseInvalidate();
    runModelCase("volume linear W mirror clamp", dvmc, false, true, kMask, u,
                 v, false, nullptr, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, wF);

    Desc dvb = dv;
    dvb.flags = (1u << 28) | (3u << 29) | (2u << 2) | (15u << 23);
    writeDesc(0x900, dvb);
    pulseInvalidate();
    float wb[8] = {-0.2f, 1.2f, 0.4f, 0.6f,
                   -0.2f, 1.2f, 0.4f, 0.6f};
    for (int l = 0; l < 8; l++) wF[l] = f2b(wb[l]);
    runModelCase("volume border W opaque white", dvb, false, false, kMask,
                 u, v, false, nullptr, nullptr, false, nullptr, nullptr,
                 nullptr, nullptr, wF);

    // TLD volume fetch (signed z in ra+7), including integer format.
    {
      uint32_t zI[32]{};
      writeDesc(0x900, dv);
      pulseInvalidate();
      for (int l = 0; l < 8; l++) {
        int x = l, y = (l * 3) & 7, z = l & 3;
        std::memcpy(&u[l], &x, 4);
        std::memcpy(&v[l], &y, 4);
        zI[l] = static_cast<uint32_t>(z);
      }
      runModelCase("volume TLD fetch z slices", dv, true, false, kMask, u, v,
                   false, nullptr, nullptr, false, nullptr, nullptr,
                   nullptr, nullptr, zI);

      Desc dvi;
      dvi.base = 0x84000; dvi.width = 4; dvi.height = 4; dvi.pitch = 16;
      dvi.mipCount = 1; dvi.layerCount = 3; dvi.format = 2;
      dvi.flags = 1u << 28;
      for (uint32_t z = 0; z < 3; z++) {
        Level l = levelOf(dvi, 0, 0);
        for (uint32_t y = 0; y < 4; y++)
          for (uint32_t x = 0; x < 4; x++)
            putTexel(l.base + z * l.slice, l.pitch, x, y,
                     static_cast<uint8_t>(10 + z * 70 + x * 11),
                     static_cast<uint8_t>(200 - z * 40 - y * 9),
                     static_cast<uint8_t>(30 + x * 30 + z * 5),
                     static_cast<uint8_t>(250 - z * 20 - y * 3));
      }
      writeDesc(0x900, dvi);
      pulseInvalidate();
      for (int l = 0; l < 6; l++) {
        int x = l & 3, y = (l >> 1) & 3, z = l % 3;
        std::memcpy(&u[l], &x, 4);
        std::memcpy(&v[l], &y, 4);
        zI[l] = static_cast<uint32_t>(z);
      }
      runModelCase("volume RGBA8_UINT TLD fetch", dvi, true, false, 0x3f, u,
                   v, false, nullptr, nullptr, false, nullptr, nullptr,
                   nullptr, nullptr, zI);
      for (int l = 0; l < 6; l++) {
        float fu = 0.12f + 0.14f * l, fv = 0.71f - 0.11f * l;
        float fw = 0.08f + 0.16f * l;
        std::memcpy(&u[l], &fu, 4);
        std::memcpy(&v[l], &fv, 4);
        wF[l] = f2b(fw);
      }
      runModelCase("volume RGBA8_UINT nearest", dvi, false, false, 0x3f, u, v,
                   false, nullptr, nullptr, false, nullptr, nullptr, nullptr,
                   nullptr, wF);
    }

    // G6.6r.4/Batch14 X1: bounded compressed 3D volume sampling.  2D-slice
    // BC1..BC5 (4x4 blocks) and standard-footprint ASTC (4x4..12x12
    // UNORM/sRGB), mips/nearest/linear/trilinear z-slice sampling, padded
    // edge blocks, and loud rejection of non-standard/HDR/dual-plane volume
    // combinations.
    {
      auto hexblk = [](const char *hex, uint8_t out[16]) {
        auto nib = [](char c) {
          return static_cast<uint8_t>(
              c >= '0' && c <= '9' ? c - '0'
              : c >= 'a' && c <= 'f' ? c - 'a' + 10
                                     : c - 'A' + 10);
        };
        for (int i = 0; i < 16; i++)
          out[i] = static_cast<uint8_t>((nib(hex[2 * i]) << 4) |
                                        nib(hex[2 * i + 1]));
      };
      auto namedBlk = [&](const char *name, uint8_t out[16]) {
        for (const AstcTestBlock &tb : kAstcTestBlocks)
          if (std::strcmp(tb.name, name) == 0) {
            hexblk(tb.hex, out);
            return;
          }
        std::memset(out, 0, 16);
      };
      uint8_t volblk[4][16];
      namedBlk("cem8_mixed_4x4", volblk[0]);
      namedBlk("cem8_zero_4x4", volblk[1]);
      namedBlk("cem5_4x4", volblk[2]);
      namedBlk("two_part_sel0_4x4", volblk[3]);

      Desc dva;
      dva.base = 0x48000; dva.width = 8; dva.height = 8; dva.pitch = 32;
      dva.mipCount = 3; dva.layerCount = 4; dva.format = 16;
      dva.flags = (1u << 28) | (15u << 23);
      for (uint32_t mip = 0; mip < 3; mip++) {
        Level l = levelOf(dva, mip, 0);
        const uint32_t bxs = (l.w + 3) / 4, bys = (l.h + 3) / 4;
        for (uint32_t z = 0; z < l.d; z++)
          for (uint32_t by = 0; by < bys; by++)
            for (uint32_t bx = 0; bx < bxs; bx++) {
              const uint32_t bi = (mip * 3 + z * 2 + by + bx) & 3u;
              putBlock(l.base + z * l.slice, l.pitch, bx, by, 16,
                       volblk[bi]);
            }
      }
      uint32_t uvi[32]{}, vvi[32]{}, wfi[32]{};
      float ua[8] = {0.03f, 0.17f, 0.31f, 0.47f,
                     0.62f, 0.78f, 0.93f, 0.99f};
      float va[8] = {0.92f, 0.23f, 0.68f, 0.11f,
                     0.54f, 0.37f, 0.81f, 0.04f};
      float wa[8] = {0.04f, 0.21f, 0.38f, 0.49f,
                     0.56f, 0.72f, 0.88f, 0.97f};
      for (int l = 0; l < 8; l++) {
        std::memcpy(&uvi[l], &ua[l], 4);
        std::memcpy(&vvi[l], &va[l], 4);
        wfi[l] = f2b(wa[l]);
      }
      writeDesc(0x900, dva);
      pulseInvalidate();
      runModelCase("ASTC volume nearest U/V/W slices", dva, false, false,
                   kMask, uvi, vvi, false, nullptr, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, wfi);
      Desc dval = dva;
      dval.filter = 1;
      writeDesc(0x900, dval);
      pulseInvalidate();
      runModelCase("ASTC volume linear U/V/W", dval, false, true, kMask, uvi,
                   vvi, false, nullptr, nullptr, false, nullptr, nullptr,
                   nullptr, nullptr, wfi);
      Desc dvat = dval;
      dvat.flags |= 2u;  // trilinear mip blend
      uint32_t lodV[32]{};
      float la[8] = {0.0f, 0.35f, 0.5f, 1.0f, 1.4f, 1.5f, 2.0f, 0.75f};
      for (int l = 0; l < 8; l++) lodV[l] = f2b(la[l]);
      writeDesc(0x900, dvat);
      pulseInvalidate();
      runModelCase("ASTC volume TXL trilinear mip depth", dvat, false, true,
                   kMask, uvi, vvi, true, lodV, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, wfi);
      // sRGB 4x4 volume: filtering/decode path with format 17.
      Desc dvas = dval;
      dvas.format = 17;
      dvas.mipCount = 1;
      dvas.flags = (1u << 28) | (15u << 23);
      writeDesc(0x900, dvas);
      pulseInvalidate();
      runModelCase("ASTC volume sRGB linear", dvas, false, true, kMask, uvi,
                   vvi, false, nullptr, nullptr, false, nullptr, nullptr,
                   nullptr, nullptr, wfi);

      // TLD z-slice fetch + padded 10x7 edge blocks (3x2 blocks per slice).
      Desc dvt;
      dvt.base = 0x49000; dvt.width = 10; dvt.height = 7; dvt.pitch = 48;
      dvt.mipCount = 1; dvt.layerCount = 2; dvt.format = 16;
      dvt.flags = (1u << 28) | (15u << 23);
      for (uint32_t z = 0; z < 2; z++) {
        Level l = levelOf(dvt, 0, 0);
        for (uint32_t by = 0; by < 2; by++)
          for (uint32_t bx = 0; bx < 3; bx++) {
            const uint32_t bi = (z + by + bx) & 3u;
            putBlock(l.base + z * l.slice, l.pitch, bx, by, 16,
                     volblk[bi]);
          }
      }
      writeDesc(0x900, dvt);
      pulseInvalidate();
      uint32_t tx[32]{}, ty[32]{}, tz[32]{};
      for (int l = 0; l < 8; l++) {
        tx[l] = static_cast<uint32_t>((l * 3) % 10);
        ty[l] = static_cast<uint32_t>((l * 5) % 7);
        tz[l] = static_cast<uint32_t>(l & 1);
      }
      runModelCase("ASTC volume TLD padded edge z slices", dvt, true, false,
                   kMask, tx, ty, false, nullptr, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, tz);
      float eu[8] = {0.97f, 0.01f, 0.52f, 0.99f,
                     0.23f, 0.77f, 0.41f, 0.88f};
      float ev[8] = {0.99f, 0.02f, 0.57f, 0.04f,
                     0.71f, 0.33f, 0.86f, 0.18f};
      float ew[8] = {0.93f, 0.07f, 0.51f, 0.34f,
                     0.68f, 0.19f, 0.82f, 0.44f};
      for (int l = 0; l < 8; l++) {
        std::memcpy(&uvi[l], &eu[l], 4);
        std::memcpy(&vvi[l], &ev[l], 4);
        wfi[l] = f2b(ew[l]);
      }
      Desc dvtl = dvt;
      dvtl.filter = 1;
      writeDesc(0x900, dvtl);
      pulseInvalidate();
      runModelCase("ASTC volume padded edge linear", dvtl, false, true, kMask,
                   uvi, vvi, false, nullptr, nullptr, false, nullptr, nullptr,
                   nullptr, nullptr, wfi);

      // Loud volume ASTC rejection matrix.
      uint32_t zeroU[32]{}, zeroV[32]{};
      Desc dneg;
      dneg.base = 0x4b000; dneg.width = 4; dneg.height = 4;
      dneg.pitch = 16; dneg.mipCount = 1; dneg.layerCount = 1;
      dneg.format = 16; dneg.flags = 1u << 28;
      uint8_t dualblk[16];
      namedBlk("cem12_dualplane_4x4", dualblk);
      putBlock(dneg.base, dneg.pitch, 0, 0, 16, dualblk);
      writeDesc(0x900, dneg);
      pulseInvalidate();
      Sample rdual = runTmu(true, 0x900, 0x1, zeroU, zeroV);
      check(rdual.fault && rdual.code == 1,
            "ASTC volume dual-plane block faults code 1");

      Desc dneg44 = dneg;
      dneg44.format = 44;  // non-standard 6x4 footprint
      uint8_t fpblk[16];
      namedBlk("cem8_mixed_4x4", fpblk);
      putBlock(dneg44.base, dneg44.pitch, 0, 0, 16, fpblk);
      writeDesc(0x900, dneg44);
      pulseInvalidate();
      Sample r44 = runTmu(true, 0x900, 0x1, zeroU, zeroV);
      check(r44.fault && r44.code == 1,
            "ASTC volume non-standard footprint faults code 1");

      Desc dneg60 = dneg;
      dneg60.format = 60;  // reserved/3D footprint id
      writeDesc(0x900, dneg60);
      pulseInvalidate();
      Sample r60 = runTmu(true, 0x900, 0x1, zeroU, zeroV);
      check(r60.fault && r60.code == 1,
            "ASTC volume reserved 3D footprint id faults code 1");

      Desc dhdr = dneg;
      dhdr.format = 16;
      dhdr.flags = (1u << 28) | (1u << 31);
      putBlock(dhdr.base, dhdr.pitch, 0, 0, 16, volblk[0]);
      writeDesc(0x900, dhdr);
      pulseInvalidate();
      Sample rhdr = runTmu(true, 0x900, 0x1, zeroU, zeroV);
      check(rhdr.fault && rhdr.code == 1,
            "ASTC volume HDR profile faults code 1");

      // Fixed random corpus: standard 2D footprints through the volume
      // contract (single-plane valid blocks decode; dual-plane/illegal blocks
      // and volume-out-of-subset formats fault code 1).
      int vrand_bad = 0, vrand_valid = 0, vrand_reject = 0;
      uint32_t vidx = 0;
      for (const AstcRandomBlock &rb : kAstcRandomBlocks) {
        if (rb.fmt < 16 || rb.fmt > 43 || rb.hdr) continue;
        uint8_t blk[16];
        hexblk(rb.hex, blk);
        uint32_t bw = 4, bh = 4;
        aurora::tex::astc_block_dims(rb.fmt, &bw, &bh);
        Desc dr;
        dr.base = 0x4a000 + (vidx & 0x1fu) * 0x40u;
        dr.width = bw; dr.height = bh; dr.pitch = 16;
        dr.mipCount = 1; dr.layerCount = 2; dr.format = rb.fmt;
        dr.flags = (1u << 28) | (15u << 23);
        putBlock(dr.base, dr.pitch, 0, 0, 16, blk);
        putBlock(dr.base + 16, dr.pitch, 0, 0, 16, blk);
        writeDesc(0x900, dr);
        pulseInvalidate();
        uint32_t ru[32]{}, rv[32]{}, rz[32]{};
        for (int l = 0; l < 32; l++) {
          ru[l] = static_cast<uint32_t>(l) % bw;
          rv[l] = (static_cast<uint32_t>(l) / bw) % bh;
          rz[l] = static_cast<uint32_t>(l) & 1u;
        }
        aurora::tex::Rgba8 probe{};
        const bool valid = aurora::tex::decode_astc(
            rb.fmt, blk, 0, 0, &probe, false, true);
        Sample got = runTmu(true, 0x900, 0xffffffffu, ru, rv, 200000, false,
                            nullptr, nullptr, false, nullptr, nullptr,
                            nullptr, nullptr, rz);
        if (!valid) {
          vrand_reject++;
          if (!got.fault || got.code != 1) {
            if (vrand_bad < 4)
              std::printf("FAIL ASTC volume random reject #%u fmt=%u "
                          "fault=%d code=%u\n",
                          vidx, rb.fmt, got.fault ? 1 : 0, got.code);
            vrand_bad++;
          }
        } else {
          vrand_valid++;
          bool lane_ok = !got.fault;
          for (int l = 0; l < 32 && lane_ok; l++) {
            auto want = modelSample(dr, 3, false, ru[l], rv[l], 0, 0, 0, 0,
                                    0, 0, rz[l], 0, 0, 0);
            lane_ok = got.r[l] == want[0] && got.g[l] == want[1] &&
                      got.b[l] == want[2] && got.a[l] == want[3];
          }
          if (!lane_ok) {
            if (vrand_bad < 4)
              std::printf("FAIL ASTC volume random decode #%u fmt=%u "
                          "fault=%d code=%u\n",
                          vidx, rb.fmt, got.fault ? 1 : 0, got.code);
            vrand_bad++;
          }
        }
        vidx++;
      }
      char vname[160];
      std::snprintf(vname, sizeof vname,
                    "ASTC volume random corpus %u blocks (%d valid / %d "
                    "rejected)",
                    vidx, vrand_valid, vrand_reject);
      check(vrand_bad == 0, vname);
    }

    // 3D shadow compare (R8 volume, nearest + trilinear PCF).
    {
      Desc dd;
      dd.base = 0x85000; dd.width = 4; dd.height = 4; dd.pitch = 4;
      dd.mipCount = 1; dd.layerCount = 2; dd.format = 12; dd.filter = 1;
      dd.flags = (1u << 28) | (1u << 6) | (3u << 16);  // LEQUAL
      for (uint32_t z = 0; z < 2; z++) {
        Level l = levelOf(dd, 0, 0);
        for (uint32_t y = 0; y < 4; y++)
          for (uint32_t x = 0; x < 4; x++)
            mem[l.base + z * l.slice + y * l.pitch + x] =
                static_cast<uint8_t>((z ? 230 - x * 40 - y * 80
                                        : 10 + x * 40 + y * 80) & 0xff);
      }
      uint32_t refs[32]{};
      for (int l = 0; l < 8; l++) {
        float fu = 0.1f + 0.11f * l, fv = 0.86f - 0.09f * l;
        float fw = 0.1f + 0.12f * l, ref = 0.25f + 0.07f * l;
        std::memcpy(&u[l], &fu, 4);
        std::memcpy(&v[l], &fv, 4);
        wF[l] = f2b(fw);
        refs[l] = f2b(ref);
      }
      writeDesc(0x900, dd);
      pulseInvalidate();
      runModelCase("volume R8 compare trilinear", dd, false, true, kMask, u,
                   v, false, nullptr, refs, false, nullptr, nullptr, nullptr,
                   nullptr, wF);
    }

    // Descriptor validation and deterministic W/z faults.
    Desc badv = dv;
    badv.layerCount = 0;
    writeDesc(0x900, badv);
    pulseInvalidate();
    Sample rv0 = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        wF);
    check(rv0.fault && rv0.code == 1, "volume depth 0 faults code 1");
    badv = dv; badv.layerCount = 257;
    writeDesc(0x900, badv);
    pulseInvalidate();
    Sample rv257 = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                          nullptr, false, nullptr, nullptr, nullptr, nullptr,
                          wF);
    check(rv257.fault && rv257.code == 1, "volume depth 257 faults code 1");
    badv = dv; badv.layerCount = 4; badv.flags |= (1u << 7);
    writeDesc(0x900, badv);
    pulseInvalidate();
    Sample rva = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, nullptr,
                        wF);
    check(rva.fault && rva.code == 1, "volume arrayed flag faults code 1");
    badv = dv; badv.layerCount = 4; badv.flags = (1u << 28) | (1u << 4);
    writeDesc(0x900, badv);
    pulseInvalidate();
    Sample rvan = runTmu(false, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         wF);
    check(!rvan.fault,
          "volume anisotropy descriptor accepted");
    // Batch 14 X1: BC1..BC5 2D-slice volumes are supported (4x4 blocks,
    // block bytes 8/16, per-slice block grid).  Use solid per-slice BC1
    // blocks so nearest/linear U/V/W and z-slice indexing are exact.
    {
      auto bc1Solid = [](uint16_t rgb565, uint8_t blk[8]) {
        blk[0] = static_cast<uint8_t>(rgb565 & 0xff);
        blk[1] = static_cast<uint8_t>(rgb565 >> 8);
        blk[2] = blk[0];
        blk[3] = blk[1];
        for (int i = 4; i < 8; i++) blk[i] = 0;
      };
      Desc dbc;
      dbc.base = 0x4c000; dbc.width = 8; dbc.height = 8; dbc.pitch = 16;
      dbc.mipCount = 1; dbc.layerCount = 3; dbc.format = 4;
      dbc.flags = (1u << 28) | (15u << 23);
      const uint16_t sliceColors[3] = {0xf800u, 0x07e0u, 0x001fu};
      for (uint32_t z = 0; z < 3; z++) {
        Level l = levelOf(dbc, 0, 0);
        uint8_t blk[8];
        bc1Solid(sliceColors[z], blk);
        for (uint32_t by = 0; by < 2; by++)
          for (uint32_t bx = 0; bx < 2; bx++)
            putBlock(l.base + z * l.slice, l.pitch, bx, by, 8, blk);
      }
      uint32_t bu[8], bv[8], bw[8];
      float cu[8] = {0.03f, 0.17f, 0.33f, 0.51f, 0.67f, 0.83f, 0.93f, 0.99f};
      float cv[8] = {0.91f, 0.27f, 0.61f, 0.12f, 0.48f, 0.76f, 0.34f, 0.89f};
      float cw[8] = {0.04f, 0.20f, 0.34f, 0.49f, 0.51f, 0.66f, 0.82f, 0.96f};
      for (int l = 0; l < 8; l++) {
        std::memcpy(&bu[l], &cu[l], 4);
        std::memcpy(&bv[l], &cv[l], 4);
        bw[l] = f2b(cw[l]);
      }
      writeDesc(0x900, dbc);
      pulseInvalidate();
      runModelCase("BC1 volume nearest z slices", dbc, false, false, kMask,
                   bu, bv, false, nullptr, nullptr, false, nullptr, nullptr,
                   nullptr, nullptr, bw);
      Desc dbcl = dbc;
      dbcl.filter = 1;
      writeDesc(0x900, dbcl);
      pulseInvalidate();
      runModelCase("BC1 volume linear U/V/W", dbcl, false, true, kMask, bu,
                   bv, false, nullptr, nullptr, false, nullptr, nullptr,
                   nullptr, nullptr, bw);
      Desc dbct = dbcl;
      dbct.flags |= 2u;  // trilinear mip path with one mip
      writeDesc(0x900, dbct);
      pulseInvalidate();
      runModelCase("BC1 volume trilinear single mip", dbct, false, true,
                   kMask, bu, bv, false, nullptr, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, bw);
    }
    // TLD z out of range / negative faults code 3.
    writeDesc(0x900, dv);
    // TLD z out of range / negative faults code 3.
    writeDesc(0x900, dv);
    pulseInvalidate();
    uint32_t zbad[32]{};
    int xb = 1, yb = 2;
    std::memcpy(&u[0], &xb, 4);
    std::memcpy(&v[0], &yb, 4);
    zbad[0] = 4;
    Sample rtz4 = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         zbad);
    check(rtz4.fault && rtz4.code == 3, "volume TLD z 4 of 4 faults code 3");
    zbad[0] = static_cast<uint32_t>(-1);
    Sample rtzm = runTmu(true, 0x900, 0x1, u, v, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         zbad);
    check(rtzm.fault && rtzm.code == 3, "volume TLD z -1 faults code 3");
  }
  // ------------------------------------------------------------------
  // G6.6p: bounded 3D/volume anisotropy + shadow-compare anisotropy.
  // ------------------------------------------------------------------
  {
    const uint32_t kMask = 0xff;
    uint32_t u[32]{}, v[32]{}, gx[32]{}, gy[32]{}, gz[32]{}, gw[32]{};
    uint32_t dxu[32]{}, dxv[32]{}, dyu[32]{}, dyv[32]{};
    uint32_t dxw[32]{}, dyw[32]{}, refs[32]{};
    for (int l = 0; l < 8; l++) {
      float fu = 0.09f + 0.11f * l, fv = 0.83f - 0.09f * l;
      std::memcpy(&u[l], &fu, 4);
      std::memcpy(&v[l], &fv, 4);
      for (int q = 8; q < 32; q += 8) {
        u[q + l] = u[l]; v[q + l] = v[l];
      }
    }

    // 2D R8 shadow compare anisotropy through implicit-LOD TEX.GRAD.
    {
      Desc d;
      d.base = 0x88000; d.width = 8; d.height = 8; d.pitch = 8;
      d.mipCount = 1; d.format = 12; d.filter = 0;
      d.flags = (1u << 6) | (3u << 16) | (3u << 4) | (15u << 23);
      for (uint32_t y = 0; y < 8; y++)
        for (uint32_t x = 0; x < 8; x++)
          mem[d.base + y * d.pitch + x] =
              static_cast<uint8_t>((25u + x * 29u + y * 17u) & 0xffu);
      for (int l = 0; l < 32; l++) {
        float m = (l & 1) ? 0.125f : 0.25f;
        float n = (l & 2) ? 0.03125f : 0.0f;
        dxu[l] = f2b(m); dxv[l] = f2b(n);
        dyu[l] = f2b(n); dyv[l] = f2b(0.125f);
        refs[l] = f2b(0.1f + 0.02f * (l & 7));
      }
      writeDesc(0x900, d);
      pulseInvalidate();
      runModelCase("2D R8 compare aniso TEX.GRAD nearest", d, false, false,
                   kMask, u, v, false, nullptr, refs, true, dxu, dxv, dyu,
                   dyv);
      Desc dl = d; dl.filter = 1;
      writeDesc(0x900, dl);
      pulseInvalidate();
      runModelCase("2D R8 compare aniso TEX.GRAD linear", dl, false, true,
                   kMask, u, v, false, nullptr, refs, true, dxu, dxv, dyu,
                   dyv);
      // Explicit-Lod0 fixed-U compare anisotropy.
      Desc dte = d;
      dte.flags = (1u << 6) | (3u << 16) | (2u << 4) | (15u << 23);
      writeDesc(0x900, dte);
      pulseInvalidate();
      runModelCase("2D R8 compare aniso TEX nearest", dte, false, false,
                   kMask, u, v, false, nullptr, refs, false, nullptr, nullptr,
                   nullptr, nullptr);
    }

    // Cube R8 shadow compare anisotropy through TEX.CUBE (implicit LOD).
    {
      Desc d;
      d.base = 0x8c000; d.width = 4; d.height = 4; d.pitch = 4;
      d.mipCount = 2; d.layerCount = 6; d.format = 12; d.filter = 1;
      d.flags = (1u << 27) | (1u << 6) | (3u << 16) | (3u << 4) |
                (15u << 23);
      for (uint32_t layer = 0; layer < 6; layer++)
        for (uint32_t m = 0; m < 2; m++) {
          Level l = levelOf(d, m, layer);
          for (uint32_t y = 0; y < l.h; y++)
            for (uint32_t x = 0; x < l.w; x++)
              mem[l.base + y * l.pitch + x] =
                  static_cast<uint8_t>((17u + layer * 31u + m * 19u +
                                        x * 23u + y * 41u) & 0xffu);
        }
      for (int l = 0; l < 32; l++) {
        float dir[3] = {0.9f, 0.1f * (l & 3), 1.0f};
        std::memcpy(&u[l], &dir[0], 4);
        std::memcpy(&v[l], &dir[1], 4);
        std::memcpy(&gz[l], &dir[2], 4);
        float m = (l & 1) ? 0.125f : 0.25f;
        dxu[l] = f2b(m); dxv[l] = f2b(0.0f);
        dyu[l] = f2b(0.0f); dyv[l] = f2b(0.0625f);
        refs[l] = f2b(0.3f);
      }
      for (uint32_t l = 0; l < 32; l++) gw[l] = 0;
      writeDesc(0x900, d);
      pulseInvalidate();
      runModelCase("cube R8 compare aniso TEX.CUBE linear", d, false, true,
                   kMask, u, v, false, nullptr, refs, true, dxu, dxv, dyu,
                   dyv, gw, gz, true);
    }

    // Volume 8x8x4 RGBA8: UV/W anisotropy with bounded tap budget.
    {
      Desc d;
      d.base = 0x90000; d.width = 8; d.height = 8; d.pitch = 32;
      d.mipCount = 3; d.layerCount = 4; d.format = 0;
      d.flags = (1u << 28) | (3u << 4) | (15u << 23);
      for (uint32_t mip = 0; mip < 3; mip++) {
        Level l = levelOf(d, mip, 0);
        for (uint32_t z = 0; z < l.d; z++)
          for (uint32_t y = 0; y < l.h; y++)
            for (uint32_t x = 0; x < l.w; x++)
              putTexel(l.base + z * l.slice, l.pitch, x, y,
                       static_cast<uint8_t>(11 + z * 53 + mip * 17 +
                                            x * 9 + y * 3),
                       static_cast<uint8_t>(220 - z * 31 - mip * 9 -
                                            x * 5 + y * 13),
                       static_cast<uint8_t>(40 + z * 19 + mip * 23 +
                                            x * 7 + y * 2),
                       static_cast<uint8_t>(255 - z * 23 - mip * 7));
      }
      for (int l = 0; l < 32; l++) {
        float wv = (0.07f + 0.11f * (l & 7));
        gw[l] = f2b(wv);
        float m = (l & 1) ? 0.125f : 0.25f;
        dxu[l] = f2b(m); dxv[l] = f2b((l & 2) ? 0.125f : 0.0f);
        dyu[l] = f2b(0.0f); dyv[l] = f2b((l & 4) ? 0.0625f : 0.0f);
        dxw[l] = f2b((l & 1) ? 0.5f : 0.0f);
        dyw[l] = f2b((l & 2) ? 0.25f : 0.0f);
      }
      writeDesc(0x900, d);
      pulseInvalidate();
      runModelCase("volume aniso 8x nearest UV/W budget", d, false, false,
                   kMask, u, v, false, nullptr, nullptr, true, dxu, dxv, dyu,
                   dyv, gw, nullptr, false, dxw, dyw);
      Desc dl = d; dl.filter = 1;
      writeDesc(0x900, dl);
      pulseInvalidate();
      runModelCase("volume aniso 8x linear UV/W budget", dl, false, true,
                   kMask, u, v, false, nullptr, nullptr, true, dxu, dxv, dyu,
                   dyv, gw, nullptr, false, dxw, dyw);
      Desc dte = d;
      dte.filter = 1;
      dte.flags = (1u << 28) | (2u << 4) | (15u << 23);
      for (int l = 0; l < 32; l++) { dxw[l] = 0; dyw[l] = 0; }
      writeDesc(0x900, dte);
      pulseInvalidate();
      runModelCase("volume fixed-axis TEX aniso linear", dte, false, true,
                   kMask, u, v, false, nullptr, nullptr, false, nullptr,
                   nullptr, nullptr, nullptr, gw);
    }

    // 3D R8 shadow compare anisotropy (nearest + linear).
    {
      Desc d;
      d.base = 0x94000; d.width = 4; d.height = 4; d.pitch = 4;
      d.mipCount = 1; d.layerCount = 2; d.format = 12;
      d.flags = (1u << 28) | (1u << 6) | (3u << 16) | (2u << 4) |
                (15u << 23);
      for (uint32_t z = 0; z < 2; z++)
        for (uint32_t y = 0; y < 4; y++)
          for (uint32_t x = 0; x < 4; x++)
            mem[d.base + z * 16 + y * 4 + x] =
                static_cast<uint8_t>((z ? 230u - x * 40u - y * 80u
                                         : 10u + x * 40u + y * 80u) &
                                     0xffu);
      for (int l = 0; l < 32; l++) {
        float fu = 0.1f + 0.11f * (l & 7);
        float fv = 0.8f - 0.09f * (l & 7);
        float fw = 0.12f + 0.1f * (l & 3);
        std::memcpy(&u[l], &fu, 4); std::memcpy(&v[l], &fv, 4);
        gw[l] = f2b(fw); refs[l] = f2b(0.25f + 0.07f * (l & 7));
        dxu[l] = f2b(0.25f); dxv[l] = f2b(0.0f);
        dyu[l] = f2b(0.0f); dyv[l] = f2b(0.0625f);
        dxw[l] = f2b(0.25f); dyw[l] = f2b(0.0f);
      }
      writeDesc(0x900, d);
      pulseInvalidate();
      runModelCase("volume R8 compare aniso nearest", d, false, false,
                   kMask, u, v, false, nullptr, refs, true, dxu, dxv, dyu,
                   dyv, gw, nullptr, false, dxw, dyw);
      Desc dl = d; dl.filter = 1;
      writeDesc(0x900, dl);
      pulseInvalidate();
      runModelCase("volume R8 compare aniso linear", dl, false, true, kMask,
                   u, v, false, nullptr, refs, true, dxu, dxv, dyu, dyv, gw,
                   nullptr, false, dxw, dyw);
    }

    // Directed bounded-budget checks (shared contract in backend.hpp).
    {
      const auto lin = aurora::abi::texture_aniso_volume(
          2 << 16, 0, 0, 1 << 16, 2 << 16, 0, 8, 4);
      check(lin.uv_taps * lin.w_taps <= 4 && lin.uv_taps >= 1 &&
                lin.w_taps >= 1 && lin.w_taps <= 4,
            "volume aniso linear budget caps sub-samples at 4");
      const auto near = aurora::abi::texture_aniso_volume(
          2 << 16, 0, 0, 1 << 16, 2 << 16, 0, 8, 8);
      check(near.uv_taps * near.w_taps <= 8 && near.w_taps <= 8,
            "volume aniso nearest budget caps sub-samples at 8");
      const auto fix = aurora::abi::texture_aniso_volume_fixed(8, 4);
      check(fix.uv_taps == 4 && fix.w_taps == 1 && fix.subsamples == 4,
            "volume fixed-axis aniso caps UV taps at the budget");
      const auto planar = aurora::abi::texture_aniso_volume(
          2 << 16, 0, 0, 1 << 16, 0, 0, 8, 4);
      check(planar.w_taps == 1 && planar.uv_taps * planar.w_taps <= 4,
            "volume zero W derivative keeps one W slice");
    }
  }
  // ------------------------------------------------------------------
  // Batch 14 X2: anisotropy/mip/LOD/cube/array/volume/shadow-compare
  // matrix closure (exact model-vs-RTL semantics + negative format matrix).
  // ------------------------------------------------------------------
  {
    const uint32_t kMask = 0xff;
    uint32_t u[32]{}, v[32]{}, gz[32]{}, refs[32]{};
    uint32_t dxu[32]{}, dxv[32]{}, dyu[32]{}, dyv[32]{};
    uint32_t layers[32]{}, lods[32]{};

    // 8x8 RGBA8 packed 4-level mip ladder for LOD clamp/bias/border/aniso.
    Desc dm;
    dm.base = 0x98000; dm.width = 8; dm.height = 8; dm.pitch = 32;
    dm.mipCount = 4; dm.format = 0; dm.flags = (15u << 23);
    for (uint32_t m = 0; m < 4; m++) {
      Level l = levelOf(dm, m, 0);
      for (uint32_t y = 0; y < l.h; y++)
        for (uint32_t x = 0; x < l.w; x++)
          putTexel(l.base, l.pitch, x, y,
                   static_cast<uint8_t>(19 + m * 47 + x * 31 + y * 11),
                   static_cast<uint8_t>(201 - m * 29 - x * 17 + y * 23),
                   static_cast<uint8_t>(43 + m * 19 + x * 13 + y * 37),
                   static_cast<uint8_t>(255 - m * 17 - x * 7 - y * 5));
    }
    for (int l = 0; l < 32; l++) {
      float fu = (l % 5) * 0.22f;
      float fv = (l % 7) * 0.14f;
      std::memcpy(&u[l], &fu, 4);
      std::memcpy(&v[l], &fv, 4);
      float m = (l & 1) ? 0.25f : 0.0625f;
      dxu[l] = f2b(m); dxv[l] = f2b(0.0f);
      dyu[l] = f2b(0.0f); dyv[l] = f2b((l & 2) ? 0.25f : 0.125f);
      float lod = 0.0f + 0.25f * (l & 7);
      lods[l] = f2b(lod);
    }
    writeDesc(0x900, dm);
    pulseInvalidate();
    runModelCase("matrix mip TXL nearest base", dm, false, false, kMask, u, v,
                 true, lods);
    Desc dmax = dm;
    dmax.filter = 1; dmax.flags = 2u | (3u << 19) | (3u << 23);
    writeDesc(0x900, dmax);
    pulseInvalidate();
    runModelCase("matrix LOD min=max=3 clamp trilinear", dmax, false, true,
                 kMask, u, v, true, lods);
    Desc dmin = dm;
    dmin.filter = 1; dmin.flags = 2u | (0u << 19) | (0u << 23) |
                                  (0x80u << 8);
    writeDesc(0x900, dmin);
    pulseInvalidate();
    runModelCase("matrix LOD clamp 0 + bias -8", dmin, false, true, kMask, u,
                 v, true, lods);
    Desc dborder = dmax;
    dborder.flags = 2u | (2u << 2) | (15u << 23);
    dborder.wrapU = 3; dborder.wrapV = 3;
    writeDesc(0x900, dborder);
    pulseInvalidate();
    runModelCase("matrix opaque-white border + trilinear", dborder, false,
                 true, kMask, u, v, true, lods);
    Desc daniso = dm;
    daniso.filter = 1;
    daniso.flags = (3u << 4) | (2u << 2) | 2u | (15u << 23);
    daniso.wrapU = 3; daniso.wrapV = 3;
    writeDesc(0x900, daniso);
    pulseInvalidate();
    runModelCase("matrix aniso 8x + white border TEX.GRAD", daniso, false,
                 true, kMask, u, v, false, nullptr, nullptr, true, dxu, dxv,
                 dyu, dyv);
    for (int l = 0; l < 32; l++) {
      float east = 0.9f, north = 0.4f;
      std::memcpy(&u[l], &east, 4);
      std::memcpy(&v[l], &north, 4);
      layers[l] = static_cast<uint32_t>(l % 3);
    }
    // 4x4x3 2D-array R8 shadow compare (all eight compare ops nearest).
    Desc da;
    da.base = 0x9a000; da.width = 4; da.height = 4; da.pitch = 4;
    da.mipCount = 1; da.layerCount = 3; da.format = 12; da.filter = 0;
    da.flags = (1u << 7) | (1u << 6) | (15u << 23);
    for (uint32_t ly = 0; ly < 3; ly++) {
      Level l = levelOf(da, 0, ly);
      for (uint32_t y = 0; y < 4; y++)
        for (uint32_t x = 0; x < 4; x++)
          mem[l.base + y * l.pitch + x] =
              static_cast<uint8_t>((31u + ly * 71u + x * 43u + y * 19u) &
                                   0xffu);
    }
    for (int l = 0; l < 32; l++) refs[l] = f2b(0.2f + 0.02f * (l & 15));
    for (uint32_t op = 0; op < 8; op++) {
      Desc d = da;
      d.flags = (1u << 7) | (1u << 6) | (op << 16) | (15u << 23);
      writeDesc(0x900, d);
      pulseInvalidate();
      char nm[96];
      std::snprintf(nm, sizeof nm,
                    "matrix array R8 shadow compare op %u nearest", op);
      runModelCase(nm, d, false, false, kMask, u, v, false, nullptr, refs,
                   false, nullptr, nullptr, nullptr, nullptr, layers);
    }
    Desc dal = da;
    dal.filter = 1;
    dal.flags = (1u << 7) | (1u << 6) | (3u << 16) | (15u << 23);
    writeDesc(0x900, dal);
    pulseInvalidate();
    runModelCase("matrix array R8 shadow compare LEQUAL linear", dal, false,
                 true, kMask, u, v, false, nullptr, refs, false, nullptr,
                 nullptr, nullptr, nullptr, layers);

    // Loud negative format/flag matrix (every case must fault code 1).
    struct BadDesc {
      const char *what;
      Desc d;
      bool tld;
      bool txl;
    };
    uint32_t zeroU[32]{}, zeroV[32]{};
    auto badBase = [&]() {
      Desc d;
      d.base = 0x9c000; d.width = 8; d.height = 8; d.pitch = 32;
      d.mipCount = 1; d.layerCount = 0; d.format = 0; d.filter = 0;
      d.flags = 0;
      for (uint32_t y = 0; y < 8; y++)
        for (uint32_t x = 0; x < 8; x++)
          putTexel(d.base, d.pitch, x, y, 10, 20, 30, 255);
      return d;
    };
    std::vector<BadDesc> bads;
    {
      Desc d = badBase(); d.flags = 1u << 6;
      bads.push_back({"compare on colour RGBA8", d, false, false});
      d = badBase(); d.format = 13;
      bads.push_back({"depth format 13 without compare", d, false, false});
      d = badBase(); d.format = 2; d.flags = 1u << 4;
      bads.push_back({"anisotropy on integer format", d, false, false});
      d = badBase(); d.format = 4; d.width = 8; d.height = 8; d.pitch = 16;
      d.flags = 1u << 4;
      bads.push_back({"anisotropy on BC1 format", d, false, false});
      d = badBase(); d.format = 16; d.width = 8; d.height = 8; d.pitch = 32;
      d.flags = 1u << 4;
      bads.push_back({"anisotropy on ASTC format", d, false, false});
      d = badBase(); d.flags = 1u << 4;
      bads.push_back({"anisotropy with TLD", d, true, false});
      d = badBase(); d.format = 12; d.flags = (1u << 6) | (1u << 28);
      d.mipCount = 1; d.layerCount = 4;
      bads.push_back({"volume compare with TLD", d, true, false});
      d = badBase(); d.format = 12; d.layerCount = 6;
      d.flags = (1u << 27) | (1u << 6);
      bads.push_back({"cube compare with TXL", d, false, true});
      d = badBase(); d.width = 8; d.height = 4; d.pitch = 32;
      d.layerCount = 6; d.flags = (1u << 27);
      bads.push_back({"non-square cube descriptor", d, false, false});
      d = badBase(); d.flags = (3u << 19) | (1u << 23);
      bads.push_back({"minLod greater than maxLod", d, false, false});
      d = badBase(); d.flags = 3u << 2;
      bads.push_back({"reserved border mode 3", d, false, false});
      d = badBase(); d.mipCount = 14;
      bads.push_back({"mip count 14 exceeds ladder", d, false, false});
      d = badBase(); d.format = 64; d.width = 4; d.height = 4; d.pitch = 16;
      d.filter = 1;
      bads.push_back({"ASTC HDR RGBA16F linear filter", d, false, false});
      d = badBase(); d.format = 64; d.width = 4; d.height = 4; d.pitch = 16;
      d.flags = 1u << 7; d.layerCount = 2;
      bads.push_back({"ASTC HDR RGBA16F arrayed", d, false, false});
      d = badBase(); d.width = 4; d.height = 4; d.pitch = 16;
      d.flags = 1u << 7; d.layerCount = 0;
      bads.push_back({"array layer count 0", d, false, false});
      d = badBase(); d.width = 4; d.height = 4; d.pitch = 16;
      d.flags = 1u << 7; d.layerCount = 257;
      bads.push_back({"array layer count 257", d, false, false});
      d = badBase(); d.flags = 1u << 29;
      bads.push_back({"reserved flag bit 29 on non-volume", d, false, false});
      d = badBase(); d.wrapU = 5;
      bads.push_back({"wrap U above 4", d, false, false});
      d = badBase(); d.wrapV = 5;
      bads.push_back({"wrap V above 4", d, false, false});
      d = badBase(); d.format = 4; d.pitch = 16; d.flags = 1u << 6;
      bads.push_back({"compare on BC1 colour format", d, false, false});
    }
    for (const BadDesc &b : bads) {
      writeDesc(0x900, b.d);
      pulseInvalidate();
      Sample s = runTmu(b.tld, 0x900, 0x1, zeroU, zeroV, 200000, b.txl);
      check(s.fault && s.code == 1, b.what);
    }
    std::printf("ok   matrix closure: %zu negative format/flag cases fault "
                "code 1\n", bads.size());
  }
  // High-bit multi-planar YCbCr TMU support (internal IDs 96..119):
  // 8/10/12/16-bit unpacking, word/pair/plane geometry, shared fixed-point
  // conversion contract and descriptor negative matrix.
  {
    const uint64_t ycBase = 0xa8000;
    auto put16 = [&](uint64_t a, uint32_t v) {
      mem[a] = static_cast<uint8_t>(v & 0xffu);
      mem[a + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    };
    auto runYcbcrCase = [&](const char *name, uint32_t fmt, uint32_t w,
                            uint32_t h, uint32_t config, uint32_t filter) {
      const uint32_t bits = yc_bits(fmt);
      const uint32_t bps = yc_bps(fmt);
      const uint32_t maxv = (1u << bits) - 1u;
      const uint32_t shift = bits >= 16 ? 0 : 16 - bits;
      const uint32_t resid_mask = bits >= 16 ? 0 : ((1u << shift) - 1u);
      const bool packed = yc_packed(fmt), packed_b = yc_packed_b(fmt);
      const bool xsub = yc_xsub(fmt), ysub = yc_ysub(fmt);
      const bool p3 = yc_3plane(fmt);
      const uint32_t cw = xsub ? w / 2 : w;
      const uint32_t ch = ysub ? h / 2 : h;
      const uint32_t block_bytes = packed ? 4u * bps : 0u;
      Desc d;
      d.base = ycBase + 0x1000;
      d.width = w;
      d.height = h;
      d.pitch = packed ? cw * block_bytes : w * bps;
      d.filter = filter;
      d.wrapU = 0; d.wrapV = 0;
      d.format = fmt;
      d.mipCount = 1;
      d.mipStride = config;
      d.flags = 0;
      d.layerCount = 0;
      auto storeSample = [&](uint64_t addr, uint32_t raw, uint32_t resid) {
        if (bps == 1) {
          mem[addr] = static_cast<uint8_t>(raw & 0xffu);
        } else {
          put16(addr, (raw << shift) | (resid & resid_mask));
        }
      };
      if (packed) {
        auto yWordIdx = [&](uint32_t x) {
          return ((x & 1u) ? 2u : 0u) + (packed_b ? 1u : 0u);
        };
        const uint32_t cbIdx = packed_b ? 0u : 1u;
        const uint32_t crIdx = packed_b ? 2u : 3u;
        for (uint32_t y = 0; y < h; ++y)
          for (uint32_t xb = 0; xb < cw; ++xb) {
            const uint64_t a = d.base + uint64_t(y) * d.pitch +
                               uint64_t(xb) * block_bytes;
            const uint32_t cbraw =
                (xb * 61u + y * 29u + 91u) % (maxv + 1u);
            const uint32_t crraw =
                (xb * 23u + y * 71u + 141u) % (maxv + 1u);
            storeSample(a + uint64_t(cbIdx) * bps, cbraw,
                        xb * 5u + y * 11u + 1u);
            storeSample(a + uint64_t(crIdx) * bps, crraw,
                        xb * 7u + y * 3u + 9u);
            for (uint32_t k = 0; k < 2; ++k) {
              const uint32_t x = xb * 2u + k;
              const uint32_t raw =
                  (x * 37u + y * 53u + 17u) % (maxv + 1u);
              storeSample(a + uint64_t(yWordIdx(x)) * bps, raw,
                          x * 13u + y * 7u + 3u);
            }
          }
      } else {
      for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
          const uint32_t raw = (x * 37u + y * 53u + 17u) % (maxv + 1u);
          storeSample(d.base + uint64_t(y) * d.pitch + uint64_t(x) * bps,
                      raw, x * 13u + y * 7u + 3u);
        }
      const uint64_t p1 = (uint64_t(d.pitch) * h + 63ull) & ~63ull;
      const uint64_t p1base = d.base + p1;
      if (p3) {
        const uint64_t p1bytes = uint64_t(cw) * ch * bps;
        const uint64_t p2base =
            d.base + ((p1 + p1bytes + 63ull) & ~63ull);
        const uint32_t cp = cw * bps;
        for (uint32_t y = 0; y < ch; ++y)
          for (uint32_t x = 0; x < cw; ++x) {
            const uint32_t cbraw = (x * 61u + y * 29u + 91u) % (maxv + 1u);
            const uint32_t crraw = (x * 23u + y * 71u + 141u) % (maxv + 1u);
            storeSample(p1base + uint64_t(y) * cp + uint64_t(x) * bps,
                        cbraw, x * 5u + y * 11u + 1u);
            storeSample(p2base + uint64_t(y) * cp + uint64_t(x) * bps,
                        crraw, x * 7u + y * 3u + 9u);
          }
      } else {
        const uint32_t cp = cw * 2 * bps;
        for (uint32_t y = 0; y < ch; ++y)
          for (uint32_t x = 0; x < cw; ++x) {
            const uint32_t cbraw = (x * 61u + y * 29u + 91u) % (maxv + 1u);
            const uint32_t crraw = (x * 23u + y * 71u + 141u) % (maxv + 1u);
            const uint64_t a = p1base + uint64_t(y) * cp +
                               uint64_t(x) * 2 * bps;
            storeSample(a, cbraw, x * 5u + y * 11u + 1u);
            storeSample(a + bps, crraw, x * 7u + y * 3u + 9u);
          }
      }
      }
      writeDesc(0x900, d);
      pulseInvalidate();
      uint32_t uu[32]{}, vv[32]{};
      const float coords[6][2] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f},
                                  {1.0f, 1.0f}, {0.31f, 0.42f},
                                  {0.73f, 0.68f}};
      for (int l = 0; l < 6; ++l) {
        std::memcpy(&uu[l], &coords[l][0], 4);
        std::memcpy(&vv[l], &coords[l][1], 4);
      }
      Sample got = runTmu(false, 0x900, 0x3f, uu, vv);
      bool all = !got.fault;
      for (int l = 0; l < 6 && all; ++l) {
        const auto want = modelYcbcr(d, uu[l], vv[l]);
        if (got.r[l] != want[0] || got.g[l] != want[1] ||
            got.b[l] != want[2] || got.a[l] != want[3]) {
          std::printf("FAIL %s lane %d: got (%08x %08x %08x %08x) want "
                      "(%08x %08x %08x %08x)\n", name, l,
                      got.r[l], got.g[l], got.b[l], got.a[l],
                      want[0], want[1], want[2], want[3]);
          all = false;
        }
      }
      if (got.fault) std::printf("FAIL %s fault code %u\n", name, got.code);
      check(all, name);
      return d;
    };
    runYcbcrCase("ycbcr 8bit 3plane420 601 nearest", 98, 8, 8,
                 yc_config(3, false, true, true, false), 0);
    runYcbcrCase("ycbcr 10bit 2plane420 rgb_identity nearest", 102, 8, 8,
                 yc_config(0, false, false, false, false), 0);
    runYcbcrCase("ycbcr 10bit 3plane444 709 narrow linear", 106, 8, 8,
                 yc_config(2, true, false, false, true), 1);
    runYcbcrCase("ycbcr 12bit 2plane422 2020 full linear", 108, 8, 8,
                 yc_config(4, false, false, false, true), 1);
    runYcbcrCase("ycbcr 12bit 3plane420 601 narrow nearest", 109, 8, 8,
                 yc_config(3, true, true, true, false), 0);
    runYcbcrCase("ycbcr 16bit 2plane420 rgb_identity alpha_zero", 112, 8, 8,
                 yc_config(0, false, false, false, false, 1), 0);
    runYcbcrCase("ycbcr 16bit 3plane422 709 linear", 115, 8, 8,
                 yc_config(2, false, true, true, false), 1);
    runYcbcrCase("ycbcr 10bit 2plane444 709 narrow linear", 117, 8, 8,
                 yc_config(2, true, false, false, true), 1);
    runYcbcrCase("ycbcr 12bit 2plane444 601 full nearest", 118, 8, 8,
                 yc_config(3, false, true, true, false), 0);
    runYcbcrCase("ycbcr 16bit 2plane444 2020 alpha_zero linear", 119, 8, 8,
                 yc_config(4, false, false, false, true, 1), 1);
    runYcbcrCase("ycbcr packed 8bit G 422 601 nearest", 167, 8, 8,
                 yc_config(3, false, true, true, false), 0);
    runYcbcrCase("ycbcr packed 8bit B 422 709 narrow linear", 168, 8, 8,
                 yc_config(2, true, false, false, true), 1);
    runYcbcrCase("ycbcr packed 10bit G 422 2020 full linear", 169, 8, 8,
                 yc_config(4, false, true, false, true), 1);
    runYcbcrCase("ycbcr packed 10bit B 422 601 narrow nearest", 170, 8, 8,
                 yc_config(3, true, false, false, false), 0);
    runYcbcrCase("ycbcr packed 12bit G 422 709 full nearest", 171, 8, 8,
                 yc_config(2, false, false, true, false), 0);
    runYcbcrCase("ycbcr packed 12bit B 422 2020 narrow linear", 172, 8, 8,
                 yc_config(4, true, true, false, true), 1);
    runYcbcrCase("ycbcr packed 16bit G 422 rgb_identity alpha_zero", 173,
                 8, 8, yc_config(0, false, false, false, false, 1), 0);
    runYcbcrCase("ycbcr packed 16bit B 422 601 linear", 174, 8, 8,
                 yc_config(3, false, true, true, true), 1);

    // Arrayed YCbCr (VK_EXT_ycbcr_image_arrays descriptor contract): layer
    // stride is the 64-byte aligned image-layer size and the F32 layer
    // coordinate selects the layer relative to the descriptor base.
    {
      Desc arr;
      arr.base = ycBase + 0x1000;
      arr.width = 8; arr.height = 8; arr.pitch = 8; arr.filter = 0;
      arr.wrapU = 0; arr.wrapV = 0; arr.format = 96;
      arr.mipCount = 1; arr.mipStride = yc_config(3, false, true, true, false);
      arr.flags = 1u << 7; arr.layerCount = 2;
      const uint64_t layerStride = 128;  // align64(64 luma + 32 chroma)
      auto fillYc420 = [&](uint64_t base) {
        for (uint32_t y = 0; y < 8; ++y)
          for (uint32_t x = 0; x < 8; ++x)
            mem[base + y * 8 + x] = static_cast<uint8_t>(
                (x * 37u + y * 53u + 17u + (base == arr.base ? 0u : 41u)) &
                0xffu);
        const uint64_t p1 = base + 64;
        for (uint32_t y = 0; y < 4; ++y)
          for (uint32_t x = 0; x < 4; ++x) {
            const uint32_t a = static_cast<uint32_t>(
                p1 + y * 8 + x * 2);
            mem[a] = static_cast<uint8_t>(
                (x * 61u + y * 29u + 91u + (base == arr.base ? 0u : 23u)) &
                0xffu);
            mem[a + 1] = static_cast<uint8_t>(
                (x * 23u + y * 71u + 141u + (base == arr.base ? 0u : 57u)) &
                0xffu);
          }
      };
      fillYc420(arr.base);
      fillYc420(arr.base + layerStride);
      writeDesc(0x900, arr);
      pulseInvalidate();
      uint32_t au[32]{}, av[32]{}, al[32]{};
      for (int l = 0; l < 6; ++l) {
        const float fu = 0.25f + 0.1f * l, fv = 0.15f + 0.13f * l;
        std::memcpy(&au[l], &fu, 4);
        std::memcpy(&av[l], &fv, 4);
        al[l] = f2b(1.0f);
      }
      Sample ag = runTmu(false, 0x900, 0x3f, au, av, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         al);
      Desc layerDesc = arr;
      layerDesc.base = arr.base + layerStride;
      bool aok = !ag.fault;
      for (int l = 0; l < 6 && aok; ++l) {
        const auto want = modelYcbcr(layerDesc, au[l], av[l]);
        if (ag.r[l] != want[0] || ag.g[l] != want[1] ||
            ag.b[l] != want[2] || ag.a[l] != want[3])
          aok = false;
      }
      check(aok, "ycbcr arrayed descriptor selects layer 1");
      for (int l = 0; l < 6; ++l) al[l] = f2b(2.0f);
      Sample ao = runTmu(false, 0x900, 0x1, au, av, 200000, false, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, nullptr,
                         al);
      check(ao.fault && ao.code == 3,
            "ycbcr arrayed layer coordinate out of range faults code 3");
    }

    // Loud descriptor rejects for high-bit YCbCr forms.
    Desc bad;
    bad.base = ycBase + 0x1000;
    bad.width = 8; bad.height = 8; bad.pitch = 8; bad.filter = 0;
    bad.wrapU = 0; bad.wrapV = 0; bad.format = 102;
    bad.mipCount = 1;
    bad.mipStride = yc_config(3, false, true, true, false);
    bad.flags = 0; bad.layerCount = 0;
    uint32_t zeroU[32]{}, zeroV[32]{};
    writeDesc(0x900, bad);
    pulseInvalidate();
    {
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr high-bit rowPitch==width rejected");
    }
    Desc badOdd = bad;
    badOdd.width = 7; badOdd.height = 8; badOdd.pitch = 14;
    writeDesc(0x900, badOdd);
    pulseInvalidate();
    {
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr high-bit 420 odd width rejected");
    }
    Desc badCfg = bad;
    badCfg.mipStride |= 1u << 20;
    writeDesc(0x900, badCfg);
    pulseInvalidate();
    {
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1,
            "ycbcr high-bit reserved config bit rejected");
    }
    writeDesc(0x900, bad);
    pulseInvalidate();
    {
      Sample s = runTmu(true, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr high-bit TLD rejected");
    }
    Desc badFmt = bad;
    badFmt.format = 175;
    writeDesc(0x900, badFmt);
    pulseInvalidate();
    {
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "format ID above 174 rejected");
    }
    // Packed single-plane 4:2:2 loud descriptor rejects.
    Desc pk;
    pk.base = ycBase + 0x1000;
    pk.width = 8; pk.height = 8; pk.pitch = 16; pk.filter = 0;
    pk.wrapU = 0; pk.wrapV = 0; pk.format = 167;
    pk.mipCount = 1;
    pk.mipStride = yc_config(3, false, true, true, false);
    pk.flags = 0; pk.layerCount = 0;
    {
      Desc b = pk; b.pitch = 8;
      writeDesc(0x900, b); pulseInvalidate();
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr packed bad rowPitch rejected");
    }
    {
      Desc b = pk; b.width = 7; b.pitch = 16;
      writeDesc(0x900, b); pulseInvalidate();
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr packed odd width rejected");
    }
    {
      Desc b = pk; b.wrapU = 1;
      writeDesc(0x900, b); pulseInvalidate();
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr packed non-clamp wrap rejected");
    }
    {
      Desc b = pk;
      writeDesc(0x900, b); pulseInvalidate();
      Sample s = runTmu(true, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr packed TLD rejected");
    }
    {
      Desc b = pk; b.format = 171; b.pitch = 16;
      writeDesc(0x900, b); pulseInvalidate();
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr packed 12bit bad rowPitch rejected");
    }
    {
      Desc b = pk; b.base = pk.base + 1;
      writeDesc(0x900, b); pulseInvalidate();
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr packed unaligned base rejected");
    }
    {
      Desc b = pk; b.flags = 1u << 7; b.layerCount = 0;
      writeDesc(0x900, b); pulseInvalidate();
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1,
            "ycbcr packed array layer count 0 rejected");
    }
    {
      Desc b = pk; b.mipStride |= 1u << 20;
      writeDesc(0x900, b); pulseInvalidate();
      Sample s = runTmu(false, 0x900, 0x1, zeroU, zeroV);
      check(s.fault && s.code == 1, "ycbcr packed reserved config rejected");
    }
  }
  // ------------------------------------------------------------------
  // VK_EXT_4444_formats generic magic-format decode (large Vulkan-magic
  // VkFormat payloads): A4R4G4B4_UNORM_PACK16 / A4B4G4R4_UNORM_PACK16.
  // ------------------------------------------------------------------
  {
    auto put4444 = [](uint64_t base, uint32_t pitch, uint32_t x, uint32_t y,
                      uint32_t h) {
      uint64_t p = base + static_cast<uint64_t>(y) * pitch + 2ull * x;
      mem[p] = static_cast<uint8_t>(h & 0xffu);
      mem[p + 1] = static_cast<uint8_t>((h >> 8) & 0xffu);
    };
    Desc dm;
    dm.base = 0xb0000; dm.width = 4; dm.height = 4; dm.pitch = 8;
    dm.mipCount = 1; dm.layerCount = 0; dm.filter = 0;
    dm.format = kMagicA4R4G4B4;
    for (uint32_t y = 0; y < 4; ++y)
      for (uint32_t x = 0; x < 4; ++x) {
        const uint32_t a = (x + y * 2u + 1u) & 0xfu;
        const uint32_t r = (x * 3u + y + 2u) & 0xfu;
        const uint32_t g = (y * 3u + x + 5u) & 0xfu;
        const uint32_t b = (x * 5u + y * 7u + 9u) & 0xfu;
        put4444(dm.base, dm.pitch, x, y,
                (a << 12) | (r << 8) | (g << 4) | b);
      }
    writeDesc(0x900, dm);
    pulseInvalidate();
    uint32_t mu[32]{}, mv[32]{};
    const float mcoord[4][2] = {{0.0f, 0.0f}, {0.3f, 0.2f}, {0.6f, 0.7f},
                                {0.9f, 0.9f}};
    for (int l = 0; l < 4; ++l) {
      std::memcpy(&mu[l], &mcoord[l][0], 4);
      std::memcpy(&mv[l], &mcoord[l][1], 4);
    }
    runModelCase("VK_EXT_4444_formats A4R4G4B4 nearest", dm, false, false,
                 0xf, mu, mv);
    for (int l = 0; l < 4; ++l) {
      uint32_t ix = l, iy = 3u - l;
      mu[l] = ix; mv[l] = iy;
    }
    runModelCase("VK_EXT_4444_formats A4R4G4B4 TLD fetch", dm, true, false,
                 0xf, mu, mv);
    Desc dmb = dm; dmb.filter = 1;
    const float mlin[4][2] = {{0.1f, 0.2f}, {0.35f, 0.4f}, {0.62f, 0.65f},
                              {0.8f, 0.9f}};
    for (int l = 0; l < 4; ++l) {
      std::memcpy(&mu[l], &mlin[l][0], 4);
      std::memcpy(&mv[l], &mlin[l][1], 4);
    }
    writeDesc(0x900, dmb);
    pulseInvalidate();
    runModelCase("VK_EXT_4444_formats A4R4G4B4 bilinear", dmb, false, true,
                 0xf, mu, mv);

    Desc dmb2 = dm;
    dmb2.base = 0xb1000;
    dmb2.format = kMagicA4B4G4R4;
    for (uint32_t y = 0; y < 4; ++y)
      for (uint32_t x = 0; x < 4; ++x) {
        const uint32_t a = (x * 2u + y + 3u) & 0xfu;
        const uint32_t r = (x + y * 5u + 1u) & 0xfu;
        const uint32_t g = (x * 7u + y + 4u) & 0xfu;
        const uint32_t b = (x + y * 3u + 8u) & 0xfu;
        put4444(dmb2.base, dmb2.pitch, x, y,
                (a << 12) | (b << 8) | (g << 4) | r);
      }
    writeDesc(0x900, dmb2);
    pulseInvalidate();
    const float mcoord2[4][2] = {{0.0f, 0.9f}, {0.35f, 0.2f},
                                 {0.7f, 0.55f}, {0.95f, 0.05f}};
    for (int l = 0; l < 4; ++l) {
      std::memcpy(&mu[l], &mcoord2[l][0], 4);
      std::memcpy(&mv[l], &mcoord2[l][1], 4);
    }
    runModelCase("VK_EXT_4444_formats A4B4G4R4 nearest", dmb2, false, false,
                 0xf, mu, mv);
    for (int l = 0; l < 4; ++l) {
      uint32_t ix = 3u - l, iy = l;
      mu[l] = ix; mv[l] = iy;
    }
    runModelCase("VK_EXT_4444_formats A4B4G4R4 TLD fetch", dmb2, true, false,
                 0xf, mu, mv);
    Desc dmb2l = dmb2; dmb2l.filter = 1;
    writeDesc(0x900, dmb2l);
    pulseInvalidate();
    for (int l = 0; l < 4; ++l) {
      std::memcpy(&mu[l], &mlin[l][0], 4);
      std::memcpy(&mv[l], &mlin[l][1], 4);
    }
    runModelCase("VK_EXT_4444_formats A4B4G4R4 bilinear", dmb2l, false, true,
                 0xf, mu, mv);

    // Loud rejections: unsupported magic payloads, non-magic >127, reserved
    // flags on the magic path and malformed texel alignment.
    struct Bad4444 { Desc d; const char *what; };
    Desc mbad = dm; mbad.format = 0xbb9ffa22u;
    Desc msmall = dm; msmall.format = 0x7b9ffa20u;
    Desc msrgb = dm; msrgb.flags = 1u;
    Desc mcmp = dm; mcmp.flags = 1u << 6;
    Desc malign = dm; malign.pitch = 7;
    Bad4444 mbads[] = {
        {mbad, "VK_EXT_4444_formats unknown magic format faults"},
        {msmall, "VK_EXT_4444_formats small-magic encoding faults"},
        {msrgb, "VK_EXT_4444_formats sRGB flag faults"},
        {mcmp, "VK_EXT_4444_formats compare flag faults"},
        {malign, "VK_EXT_4444_formats odd row pitch faults"}};
    for (const Bad4444 &b : mbads) {
      writeDesc(0x900, b.d);
      pulseInvalidate();
      Sample r = runTmu(false, 0x900, 0x1, mu, mv);
      check(r.fault && r.code == 1, b.what);
    }
  }
  testGenericFormats();
  std::printf("tmu-tb summary: cycles=%llu mem=%llu insts=%u tlds=%u "
              "txl=%u texels=%u bilinear=%u trilinear=%u faults=%u hits=%u "
              "misses=%u memReqs=%u\n",
              (unsigned long long)cycles, (unsigned long long)memReqs,
              dut->io_stats_insts, dut->io_stats_tlds, dut->io_stats_txl,
              dut->io_stats_texels, dut->io_stats_bilinear,
              dut->io_stats_trilinear, dut->io_stats_faults,
              dut->io_stats_cache_hits, dut->io_stats_cache_misses,
              dut->io_stats_cache_memReqs);

  delete dut;
  if (failures) {
    std::printf("FAIL %d check(s)\n", failures);
    return 1;
  }
  std::printf("PASS all tmu checks\n");
  return 0;
}
