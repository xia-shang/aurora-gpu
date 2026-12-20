// Directed ASTC LDR blocks generated from the public Khronos ASTC
// specification by the test encoder; shared by tmu_tb.cpp and
// test_textures.cpp.  Every positive block decodes in every footprint
// texel; every negative block is an out-of-subset/illegal encoding.
#pragma once
#include <cstdint>
struct AstcTestBlock {
  const char *name;
  uint32_t fmt;
  uint32_t bw, bh;
  const char *hex;
  bool negative;
};
static const AstcTestBlock kAstcTestBlocks[] = {
  {"void_4x4", 16, 4, 4, "fcfdffffffffffff34127856bc9af0de", false},
  {"void_ext_6x6", 18, 6, 6, "fc0d000200000800ffff00800001ffff", false},
  {"cem8_zero_4x4", 16, 4, 4, "530015903db865e00100000000000000", false},
  {"cem8_mixed_4x4", 16, 4, 4, "5300cd2950f479900100a86e5433ca19", false},
  {"cem8_mixed_4x4_srgb", 17, 4, 4, "5300cd2950f479900100a86e5433ca19", false},
  {"cem12_dualplane_4x4", 16, 4, 4, "418491293ca451b865cc01c0cc33cc33", false},
  {"cem5_4x4", 16, 4, 4, "53a0f429e01500000000c4f7358d6511", false},
  {"cem6_4x4", 16, 4, 4, "53c0b8c9649001000000c4f7358d6511", false},
  {"cem10_4x4", 16, 4, 4, "5340a5b5787c29cc0100c4f7358d6511", false},
  {"cem0_4x4", 16, 4, 4, "53008c68010000000000c4f7358d6511", false},
  {"cem1_4x4", 16, 4, 4, "5320c890010000000000c4f7358d6511", false},
  {"cem4_4x4", 16, 4, 4, "53806851b8b500000000c4f7358d6511", false},
  {"cem9_4x4", 16, 4, 4, "5320c92c91c92c690100c4f7358d6511", false},
  {"cem13_4x4", 16, 4, 4, "53a069c964961c6d2410c4f7358d6511", false},
  {"two_part_sel0_4x4", 16, 4, 4, "afc91930c31873711e042e2017118410", false},
  {"two_part_sel1_4x4", 16, 4, 4, "53a889040599568b871b7c8d45afb908", false},
  {"two_part_dualplane_4x4", 16, 4, 4, "1f2d2b100b57562cf8f3633497116902", false},
  {"cem8_6x6", 18, 6, 6, "0801cfb2917319363636363636363636", false},
  {"cem8_6x6_srgb", 19, 6, 6, "0801cfb2917319363636363636363636", false},
  {"cem12_6x6_grid5", 18, 6, 6, "f380978dbc54001e537854e15d857315", false},
  {"cem8_8x8_grid4", 20, 8, 8, "530059e0439d2b120100af19617cbd08", false},
  {"cem8_8x8_grid4_srgb", 21, 8, 8, "530059e0439d2b120100af19617cbd08", false},
  {"cem12_8x8_dual", 20, 8, 8, "0e8707b2d17253d8cbd801404a848c00", false},
  {"luma8_8x8_grid4_p1", 20, 8, 8, "5322f0b80100de6a6994609253cc0802", false},
  {"neg_hdr_cem2", 16, 4, 4, "5340c890010000000000000000000000", true},
  {"neg_hdr_cem11", 16, 4, 4, "5360030406080a0c0000000000000000", true},
  {"neg_3part", 16, 4, 4, "53700050555555555515000000000000", true},
  {"neg_4part", 16, 4, 4, "53780050555555555515000000000000", true},
  {"neg_reserved_mode", 16, 4, 4, "c0010000000000000000000000000000", true},
  {"neg_void_reserved", 16, 4, 4, "fc09000200000800ffff00800001ffff", true},
  {"neg_void_hdr", 16, 4, 4, "fcffffffffffffff34127856bc9af0de", true},
  {"neg_void_extent", 16, 4, 4, "c0a1000a000000000000000000000000", true},
  {"neg_grid_gt_footprint", 16, 4, 4, "d3000000000000000000000000000000", true},
  {"neg_weight_bits_small", 16, 4, 4, "0d010000000000000000000000000000", true},
  {"neg_weight_bits_large", 16, 4, 4, "53060000000000000000000000000000", true},
  {"fp_5x4_cem8", 22, 5, 4, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_5x4_srgb_cem8", 23, 5, 4, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_5x5_cem8", 24, 5, 5, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_6x5_cem8", 26, 6, 5, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_8x5_cem8", 28, 8, 5, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_8x6_cem8", 30, 8, 6, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_10x5_cem8", 32, 10, 5, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_10x6_cem8", 34, 10, 6, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_10x8_cem8", 36, 10, 8, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_10x10_cem8", 38, 10, 10, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_12x10_cem8", 40, 12, 10, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_12x12_cem8", 42, 12, 12, "5300cd2950f479900100a86e5433ca19", false},
  {"fp_12x12_srgb_cem8", 43, 12, 12, "5300cd2950f479900100a86e5433ca19", false},
  {"neg_hdr_cem3", 16, 4, 4, "536014903db865e00100000000000000", true},
  {"neg_hdr_cem7", 16, 4, 4, "53e014903db865e00100000000000000", true},
  {"neg_hdr_cem14", 16, 4, 4, "53c015903db865e00100000000000000", true},
  {"neg_hdr_cem15", 16, 4, 4, "53e015903db865e00100000000000000", true},
};
