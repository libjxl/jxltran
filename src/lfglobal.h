// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// DC / LF global bundle prefix: patches, splines, then photon-noise LUT (80
// bits). Matches libjxl FrameDecoder::ProcessDCGlobal order (dec_frame.cc).

#ifndef TOOLS_JXLTRAN_LFGLOBAL_H_
#define TOOLS_JXLTRAN_LFGLOBAL_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "bits.h"
#include "frame_header.h"
#include "image_header.h"

namespace jxltran {

struct ParsedCodestream;

static constexpr size_t kNumReferenceSlots = 4;

// Padded pixel grid used by libjxl PatchDictionary::Decode (FrameDimensions
// xsize_padded / ysize_padded).
bool LfGlobalPaddedPatchCanvas(const FrameHeader& fh, const ImageMetadata& meta,
                               uint32_t canvas_w, uint32_t canvas_h,
                               size_t* xsize_padded, size_t* ysize_padded);

// After decoding frames [0, frame_index), each slot holds the padded (W,H) of
// the last frame that saved into that slot, or (0,0) if empty. Matches
// reference buffer sizes used for patch dictionary bounds checks.
void LfGlobalReferenceSlotSizes(const ParsedCodestream& cs, size_t frame_index,
                                const ImageMetadata& meta, uint32_t canvas_w,
                                uint32_t canvas_h,
                                std::array<std::pair<size_t, size_t>,
                                           kNumReferenceSlots>* out);

// Quantized spline (lib/jxl/splines.h QuantizedSpline), decoded form only.
struct QuantizedSplineData {
  std::vector<std::pair<int64_t, int64_t>> control_points;
  std::array<std::array<int32_t, 32>, 3> color_dct{};
  std::array<int32_t, 32> sigma_dct{};
};

struct LfGlobalSplines {
  int32_t quantization_adjustment = 0;
  std::vector<std::pair<float, float>> starting_points;
  std::vector<QuantizedSplineData> splines;
};

// VarDCT LfChannelCorrelation (libjxl ColorCorrelation::DecodeDC): 1-bit
// all_default, or colour_factor U32 + base_correlation_x/b F16 + x/b_factor_lf
// u(8). |colour_factor_selector| is the U32 selector read from the bitstream
// (-1 = canonical first fit, for bundles built by jxltran).
struct LfChanCorr {
  bool all_default = true;
  uint32_t colour_factor = 84;
  uint16_t base_x_f16 = 0;       // 0.0
  uint16_t base_b_f16 = 0x3c00;  // 1.0
  uint8_t x_factor_lf = 128;
  uint8_t b_factor_lf = 128;
  int colour_factor_selector = -1;

  bool operator==(const LfChanCorr& o) const {
    if (all_default != o.all_default) return false;
    if (all_default) return true;
    return colour_factor == o.colour_factor && base_x_f16 == o.base_x_f16 &&
           base_b_f16 == o.base_b_f16 && x_factor_lf == o.x_factor_lf &&
           b_factor_lf == o.b_factor_lf &&
           colour_factor_selector == o.colour_factor_selector;
  }
  bool operator!=(const LfChanCorr& o) const { return !(*this == o); }
};

// U32 distribution of LfChannelCorrelation.colour_factor.
static constexpr U32Dist kColourFactorDists[4] = {
    U32Dist::Imm(84), U32Dist::Imm(256), U32Dist::BitsOffset(8, 2),
    U32Dist::BitsOffset(16, 258)};

struct LfGlobalThroughNoise {
  // Bit offset within the LF-global section (|br| at entry = 0) where spline
  // entropy begins; equals |noise_lut_start_bit| when kSplines is false.
  size_t splines_entropy_start_bit = 0;
  // Bit offset from the start of the LF-global TOC section bitstream where the
  // 8×10-bit noise LUT begins (or would begin if kNoise were set).
  size_t noise_lut_start_bit = 0;
  std::optional<LfGlobalSplines> splines;
  // Bit i set when the patch dictionary reads reference slot i. Such a slot
  // must hold a frame saved before the colour transform (libjxl
  // dec_patch_dictionary.cc: "Patches cannot use frames saved post color
  // transforms").
  uint32_t patch_ref_slot_mask = 0;
  // When kFrameFlagNoise, the verbatim 80-bit LUT read from the bitstream.
  bool noise_lut_bytes_valid = false;
  std::array<uint8_t, 10> noise_lut_bytes{};

  // DequantMatrices::DecodeDC immediately after the noise block (or noise
  // insert point): 1-bit all_default, or 0 + 3×F16 wire values (pre-×1/128).
  size_t dc_quant_start_bit = 0;
  size_t dc_quant_end_bit = 0;
  bool dc_quant_all_default = true;
  std::array<uint16_t, 3> dc_quant_f16_bits{};

  // VarDCT only: QuantizerParams bundle (libjxl Quantizer::Decode) immediately
  // after the LF dequant region — global_scale U32 then quant_dc U32.
  bool quantizer_parsed = false;
  size_t quantizer_start_bit = 0;
  size_t quantizer_end_bit = 0;
  uint32_t quantizer_global_scale = 0;
  uint32_t quantizer_quant_dc = 0;

  // VarDCT only: block context map (parsed, not decoded further) and the
  // LfChannelCorrelation bundle right after it.
  bool chan_corr_parsed = false;
  size_t block_ctx_start_bit = 0;
  size_t chan_corr_start_bit = 0;
  size_t chan_corr_end_bit = 0;
  LfChanCorr chan_corr;
};

// Reads / writes an LfChannelCorrelation bundle. |cf_selector| < 0 writes the
// canonical (first-fit) U32 selector for colour_factor.
bool ReadLfChanCorr(BitReader& br, LfChanCorr* out);
void WriteLfChanCorr(BitWriter& bw, const LfChanCorr& cc, int cf_selector);

bool DecodeSplinesBundle(BitReader& br, size_t num_pixels,
                         LfGlobalSplines* out);

// |br| must be sized to the LF-global section bytes only (first TOC entry when
// present). Advances |br| past patches, splines, and the 80-bit noise LUT when
// kNoise; leaves |br| at the first bit after the LF channel dequantization
// bundle (DecodeDC). On success, fills |out| and |br.pos()| is the first bit
// after that bundle within the section.
bool ReadLfGlobalThroughNoise(
    BitReader& br, const FrameHeader& fh, const ImageMetadata& meta,
    uint32_t canvas_w, uint32_t canvas_h,
    const std::array<std::pair<size_t, size_t>, kNumReferenceSlots>& ref_slots,
    LfGlobalThroughNoise* out);

}  // namespace jxltran

#endif  // TOOLS_JXLTRAN_LFGLOBAL_H_
