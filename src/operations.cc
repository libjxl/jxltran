// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "operations.h"

#include <algorithm>
#include <functional>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "bits.h"
#include "codestream.h"
#include "entropy.h"
#include "frame_header.h"
#include "photon_noise.h"
#include "printf_macros.h"
#include "lfglobal.h"
#include "orientation_compose.h"
#include "restoration_filter.h"
#include "spline_io.h"

namespace jxltran {

namespace {

constexpr float kImplicitIntensityTargetNits = 255.f;

static bool BitDepthOkForExtra(const BitDepth& bd) {
  if (bd.float_sample) {
    if (bd.bits_per_sample < 5u || bd.bits_per_sample > 32u) return false;
    if (bd.exp_bits < 2u || bd.exp_bits > 8u) return false;
    const int mant =
        static_cast<int>(bd.bits_per_sample) - static_cast<int>(bd.exp_bits) -
        1;
    if (mant < 2 || mant > 23) return false;
    return true;
  }
  return bd.bits_per_sample >= 1u && bd.bits_per_sample <= 31u;
}

// Main image header BitDepth: integer paths allow up to 32 bits (U32 selector).
static bool BitDepthOkForMainImage(const BitDepth& bd) {
  if (bd.float_sample) {
    return BitDepthOkForExtra(bd);
  }
  return bd.bits_per_sample >= 1u && bd.bits_per_sample <= 32u;
}

static void NormalizeToneMappingBundle(ToneMapping* tm) {
  if (tm->all_default) return;
  if (tm->relative_to_max_display) return;
  if (tm->min_nits != FloatToF16Bits(0.f)) return;
  if (tm->linear_below != FloatToF16Bits(0.f)) return;
  const float it = F16BitsToFloat(tm->intensity_target);
  if (!std::isfinite(it)) return;
  if (std::fabs(it - kImplicitIntensityTargetNits) > 1e-3f) return;
  *tm = ToneMapping{};
}

}  // namespace

bool ApplyHeaderMod(ParsedCodestream* cs, const HeaderMod& mod) {
  ImageMetadata* m = &cs->image.metadata;
  if (mod.have_tone_mapping_snapshot) {
    m->tone_mapping = mod.tone_mapping_snapshot;
    NormalizeToneMappingBundle(&m->tone_mapping);
    if (mod.collapse_to_packed_all_default_image_metadata &&
        m->tone_mapping.all_default) {
      m->all_default = true;
    }
  }
  if (mod.set_orientation != 0) {
    if (mod.set_orientation < 1 || mod.set_orientation > 8) {
      fprintf(stderr,
              "jxltran: --set-orientation value %u is out of range [1,8]\n",
              mod.set_orientation);
      return false;
    }
    m->orientation = mod.set_orientation;
    if (mod.set_orientation != 1) {
      m->all_default = false;
    }
  }

  if (mod.set_bits_per_sample != 0) {
    m->bit_depth.bits_per_sample = mod.set_bits_per_sample;
    m->all_default = false;
  }
  if (mod.set_main_float_sample) {
    m->bit_depth.float_sample = mod.main_float_sample;
    m->all_default = false;
  }
  if (mod.set_main_exp_bits) {
    m->bit_depth.exp_bits = mod.main_exp_bits;
    m->all_default = false;
  }
  if (mod.set_bits_per_sample != 0 || mod.set_main_float_sample ||
      mod.set_main_exp_bits) {
    if (!BitDepthOkForMainImage(m->bit_depth)) {
      fprintf(stderr,
              "jxltran: invalid main bit depth (integer: 1..32 bits; float: "
              "same rules as extra channels: total bits 5..32, exp_bits 2..8, "
              "mantissa 2..23)\n");
      return false;
    }
  }

  if (mod.have_set_num_loops) {
    if (!m->have_animation) {
      fprintf(stderr,
              "jxltran: --set-num-loops requires an animated image "
              "(have_animation=true)\n");
      return false;
    }
    m->animation.num_loops = mod.set_num_loops;
  }

  if (mod.have_set_tps) {
    if (!m->have_animation) {
      fprintf(stderr,
              "jxltran: --set-tps requires an animated image "
              "(have_animation=true)\n");
      return false;
    }
    m->animation.tps_numerator = mod.set_tps_numerator;
    m->animation.tps_denominator = mod.set_tps_denominator;
  }

  if (mod.have_set_intensity_target) {
    if (mod.have_tone_mapping_snapshot) {
      fprintf(stderr,
              "jxltran: internal error: intensity target and tone-mapping "
              "snapshot both set\n");
      return false;
    }
    if (m->all_default) {
      if (mod.intensity_target_to_default_bundle) {
        return true;
      }
      // Expand packed image metadata in memory to explicit decoder-default
      // fields (already represented in |*m| after ReadImageMetadata skipped
      // them) so ToneMapping and other header writes can be emitted.
      m->all_default = false;
    }
    if (mod.intensity_target_to_default_bundle) {
      m->tone_mapping = ToneMapping{};
    } else {
      if (!std::isfinite(mod.intensity_target_nits) ||
          !(mod.intensity_target_nits > 0.f)) {
        fprintf(stderr,
                "jxltran: --set-intensity-target: expected a finite value > 0 "
                "(nits), or 'default'\n");
        return false;
      }
      if (m->tone_mapping.all_default) {
        m->tone_mapping.all_default = false;
        m->tone_mapping.intensity_target =
            FloatToF16Bits(mod.intensity_target_nits);
        m->tone_mapping.min_nits = FloatToF16Bits(0.f);
        m->tone_mapping.relative_to_max_display = false;
        m->tone_mapping.linear_below = FloatToF16Bits(0.f);
      } else {
        m->tone_mapping.all_default = false;
        m->tone_mapping.intensity_target =
            FloatToF16Bits(mod.intensity_target_nits);
      }
      NormalizeToneMappingBundle(&m->tone_mapping);
    }
  }

  for (const ExtraChannelHeaderPatch& p : mod.extra_channel_patches) {
    if (p.index >= m->ec_info.size()) {
      fprintf(stderr,
              "jxltran: --set-extra-channel: channel index %" PRIuS " is out of "
              "range (num_extra=%" PRIuS ")\n",
              p.index, static_cast<size_t>(m->num_extra));
      return false;
    }
    ExtraChannelInfo& ec = m->ec_info[p.index];
    if (p.set_d_alpha) {
      ec.d_alpha = p.d_alpha;
      if (ec.d_alpha) {
        ec.type = ExtraChannelType::kAlpha;
        ec.name.clear();
        ec.bit_depth = m->bit_depth;
        ec.alpha_associated = false;
        ec.spot_red = ec.spot_green = ec.spot_blue = ec.spot_solidity = 0;
        ec.cfa_channel = 1;
      }
    }
    if (!ec.d_alpha) {
      if (p.set_type) {
        ec.type = p.type;
      }
      if (p.set_ec_bits_per_sample || p.set_ec_float_sample ||
          p.set_ec_exp_bits) {
        BitDepth merged = ec.bit_depth;
        if (p.set_ec_bits_per_sample) {
          merged.bits_per_sample = p.bit_depth.bits_per_sample;
        }
        if (p.set_ec_float_sample) {
          merged.float_sample = p.bit_depth.float_sample;
        }
        if (p.set_ec_exp_bits) {
          merged.exp_bits = p.bit_depth.exp_bits;
        }
        if (!BitDepthOkForExtra(merged)) {
          fprintf(stderr,
                  "jxltran: --set-extra-channel: invalid bit depth (integer "
                  "channels: 1..31 bits; float: total bits 5..32, exp_bits "
                  "2..8, mantissa 2..23)\n");
          return false;
        }
        ec.bit_depth = merged;
      }
      if (p.set_name) {
        ec.name = p.name;
      }
      if (p.set_alpha_associated) {
        if (ec.type != ExtraChannelType::kAlpha) {
          fprintf(stderr,
                  "jxltran: --set-extra-channel: alpha_associated applies only "
                  "to type alpha\n");
          return false;
        }
        ec.alpha_associated = p.alpha_associated;
      }
      if (p.set_spot_r) ec.spot_red = FloatToF16Bits(p.spot_r);
      if (p.set_spot_g) ec.spot_green = FloatToF16Bits(p.spot_g);
      if (p.set_spot_b) ec.spot_blue = FloatToF16Bits(p.spot_b);
      if (p.set_spot_solidity) {
        ec.spot_solidity = FloatToF16Bits(p.spot_solidity);
      }
      if (p.set_cfa_channel) {
        ec.cfa_channel = p.cfa_channel;
      }
    }
    m->all_default = false;
  }

  return true;
}

bool RestoreExtraChannelInfoAtIndex(ParsedCodestream* cs, size_t index,
                                    const ExtraChannelInfo& snap) {
  ImageMetadata* m = &cs->image.metadata;
  if (index >= m->ec_info.size()) return false;
  m->ec_info[index] = snap;
  m->all_default = false;
  return true;
}

// Output pixel (px,py) samples input pixel (px+dx, py+dy). Equivalently,
// input (ix,iy) appears at output (ix-dx, iy-dy). The codestream canvas size
// (SizeHeader) becomes new_w x new_h; Regular / SkipProgressive frame headers
// keep the same encoded dimensions (crop_width x crop_height, or full canvas
// when !have_crop) with updated origins. The decoder only composites the
// overlap with the canvas. LF and ReferenceOnly frame headers are left
// unchanged in memory; WriteCodestream emits those frames verbatim from the
// original codestream so their bit length and TOC stay aligned with payload.

static void ClearRedundantFullCanvasCrop(FrameHeader* fh, uint32_t canvas_w,
                                         uint32_t canvas_h) {
  if (!fh->have_crop) return;
  if (fh->frame_type == kFrameTypeLF ||
      fh->frame_type == kFrameTypeReferenceOnly) {
    return;
  }
  const int32_t x0 = UnpackSigned(fh->ux0);
  const int32_t y0 = UnpackSigned(fh->uy0);
  if (x0 == 0 && y0 == 0 && fh->crop_width == canvas_w &&
      fh->crop_height == canvas_h) {
    fh->have_crop = false;
    fh->ux0 = 0;
    fh->uy0 = 0;
    fh->crop_width = 0;
    fh->crop_height = 0;
  }
}

bool ApplyCrop(ParsedCodestream* cs, int32_t dx, int32_t dy, uint32_t new_w,
               uint32_t new_h) {
  const uint32_t old_w = cs->image.size.width;
  const uint32_t old_h = cs->image.size.height;

  if (new_w == 0 || new_h == 0) {
    fprintf(stderr, "jxltran: crop dimensions must be non-zero\n");
    return false;
  }

  if (new_w == old_w && new_h == old_h && dx == 0 && dy == 0) {
    return true;
  }

  // LF frames cannot carry their own crop (no custom size or origin): their
  // size follows the image size, so their data would no longer match.
  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (cs->frames[fi].frame.frame_type == kFrameTypeLF) {
      fprintf(stderr,
              "jxltran: --crop: frame %" PRIuS
              " is an LF frame (progressive DC), whose size is tied to the "
              "image size; cropping such files is not supported\n",
              fi);
      return false;
    }
  }

  cs->image.size.width = new_w;
  cs->image.size.height = new_h;

  for (FramedUnit& fu : cs->frames) {
    FrameHeader* fh = &fu.frame;
    const uint32_t ft = fh->frame_type;

    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) {
      continue;
    }

    if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) {
      continue;
    }

    int64_t x0;
    int64_t y0;
    uint32_t fw;
    uint32_t fhh;
    if (!fh->have_crop) {
      x0 = 0;
      y0 = 0;
      fw = old_w;
      fhh = old_h;
    } else {
      x0 = UnpackSigned(fh->ux0);
      y0 = UnpackSigned(fh->uy0);
      fw = fh->crop_width;
      fhh = fh->crop_height;
    }

    const int64_t nx = x0 - static_cast<int64_t>(dx);
    const int64_t ny = y0 - static_cast<int64_t>(dy);
    if (nx < std::numeric_limits<int32_t>::min() ||
        nx > std::numeric_limits<int32_t>::max() ||
        ny < std::numeric_limits<int32_t>::min() ||
        ny > std::numeric_limits<int32_t>::max()) {
      fprintf(stderr, "jxltran: crop: frame origin overflow\n");
      return false;
    }

    fh->all_default = false;
    fh->have_crop = true;
    fh->ux0 = PackSigned(static_cast<int32_t>(nx));
    fh->uy0 = PackSigned(static_cast<int32_t>(ny));
    fh->crop_width = fw;
    fh->crop_height = fhh;

    ClearRedundantFullCanvasCrop(fh, new_w, new_h);
  }

  return true;
}

bool ApplySetFrameRegionFromDisplay(ParsedCodestream* cs, size_t frame_index,
                                    uint32_t display_space_orientation,
                                    int32_t display_x, int32_t display_y,
                                    uint32_t display_w, uint32_t display_h,
                                    bool* out_changed) {
  if (out_changed) *out_changed = false;
  if (frame_index >= cs->frames.size()) {
    fprintf(stderr,
            "jxltran: --set-frame-region: frame index %" PRIuS " out of range\n",
            frame_index);
    return false;
  }
  FramedUnit& fu = cs->frames[frame_index];
  FrameHeader* fh = &fu.frame;
  const uint32_t ft = fh->frame_type;
  if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) {
    fprintf(stderr,
            "jxltran: --set-frame-region: frame %" PRIuS " cannot be repositioned "
            "(LF or reference-only)\n",
            frame_index);
    return false;
  }
  if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) {
    fprintf(stderr,
            "jxltran: --set-frame-region: frame %" PRIuS " has unsupported type\n",
            frame_index);
    return false;
  }
  uint32_t orient = display_space_orientation;
  if (orient < 1 || orient > 8) orient = 1;
  const uint32_t canvas_w = cs->image.size.width;
  const uint32_t canvas_h = cs->image.size.height;

  int64_t sx_old = 0;
  int64_t sy_old = 0;
  uint64_t rw = canvas_w;
  uint64_t rh = canvas_h;
  if (fh->have_crop) {
    sx_old = UnpackSigned(fh->ux0);
    sy_old = UnpackSigned(fh->uy0);
    rw = fh->crop_width;
    rh = fh->crop_height;
  }

  int64_t cur_dx = 0;
  int64_t cur_dy = 0;
  uint64_t cur_dw = 0;
  uint64_t cur_dh = 0;
  StorageRectToDisplayAabb(orient, canvas_w, canvas_h, sx_old, sy_old, rw, rh,
                           &cur_dx, &cur_dy, &cur_dw, &cur_dh);

  if (!fh->have_crop) {
    if (static_cast<uint64_t>(display_w) != cur_dw ||
        static_cast<uint64_t>(display_h) != cur_dh) {
      fprintf(stderr,
              "jxltran: --set-frame-region: frame %" PRIuS " covers the full canvas; "
              "only the current WxH+offsets are allowed (reposition is not "
              "supported)\n",
              frame_index);
      return false;
    }
    if (static_cast<int64_t>(display_x) == cur_dx &&
        static_cast<int64_t>(display_y) == cur_dy) {
      return true;
    }
    fprintf(stderr,
            "jxltran: --set-frame-region: frame %" PRIuS " covers the full canvas; "
            "cannot change origin\n",
            frame_index);
    return false;
  }

  if (static_cast<uint64_t>(display_w) != cur_dw ||
      static_cast<uint64_t>(display_h) != cur_dh) {
    fprintf(stderr,
            "jxltran: --set-frame-region: frame %" PRIuS " display size must stay "
            "%llu x %llu (got %u x %u)\n",
            frame_index,
            static_cast<unsigned long long>(cur_dw),
            static_cast<unsigned long long>(cur_dh),
            static_cast<unsigned>(display_w), static_cast<unsigned>(display_h));
    return false;
  }

  int32_t nsx = 0;
  int32_t nsy = 0;
  if (!DisplayAabbMinToStorageCropOrigin(
          orient, canvas_w, canvas_h, static_cast<int64_t>(display_x),
          static_cast<int64_t>(display_y), rw, rh, &nsx, &nsy)) {
    return false;
  }
  if (nsx == static_cast<int32_t>(sx_old) && nsy == static_cast<int32_t>(sy_old)) {
    return true;
  }

  if (out_changed) *out_changed = true;
  fh->all_default = false;
  fh->have_crop = true;
  fh->ux0 = PackSigned(nsx);
  fh->uy0 = PackSigned(nsy);
  fh->crop_width = static_cast<uint32_t>(rw);
  fh->crop_height = static_cast<uint32_t>(rh);
  ClearRedundantFullCanvasCrop(fh, canvas_w, canvas_h);
  return true;
}

namespace {

constexpr float kGabDef1 = 1.1f * 0.104699568f;
constexpr float kGabDef2 = 1.1f * 0.055680538f;
// Bounds on s = w1+w2 per XYB channel (decoder neighbor kernel shape). Default
// sum is kGabSumDef (~0.176). Sharpen/blur shift the same amount in logit(s)
// space so equal --gab-blur=A and --gab-sharpen=A cancel; sharpen amount 1
// from the default sum moves s halfway toward the min sum (max sharp).
constexpr float kGabSumMin = -0.4f;
constexpr float kGabSumMax = 2.0f;
constexpr float kGabSumSpan = kGabSumMax - kGabSumMin;
constexpr float kGabSumDef = kGabDef1 + kGabDef2;
constexpr float kGabLogitEpsilon = 1e-7f;
// Snap within this tolerance of implicit defaults to gab_custom=false (F16
// quantization + logit round-trip).
constexpr float kGabSnapToImplicitEps = 1.5e-4f;

bool GabPairOk(float w1, float w2) {
  return std::abs(1.0f + (w1 + w2) * 4.0f) >= 1e-8f;
}

bool GabRfOk(const ParsedRestorationFilter& rf) {
  if (!rf.gab || !rf.gab_custom) return true;
  return GabPairOk(rf.gab_x_weight1, rf.gab_x_weight2) &&
         GabPairOk(rf.gab_y_weight1, rf.gab_y_weight2) &&
         GabPairOk(rf.gab_b_weight1, rf.gab_b_weight2);
}

void SetStandardGab(ParsedRestorationFilter* rf, const float w1[3],
                    const float w2[3]) {
  rf->all_default = false;
  rf->gab = true;
  rf->gab_custom = true;
  rf->gab_x_weight1 = w1[0];
  rf->gab_x_weight2 = w2[0];
  rf->gab_y_weight1 = w1[1];
  rf->gab_y_weight2 = w2[1];
  rf->gab_b_weight1 = w1[2];
  rf->gab_b_weight2 = w2[2];
}

float GabClampSum(float s) {
  return std::min(std::max(s, kGabSumMin), kGabSumMax);
}

float GabSumToU(float s) {
  s = GabClampSum(s);
  float p = (s - kGabSumMin) / kGabSumSpan;
  p = std::min(std::max(p, kGabLogitEpsilon), 1.f - kGabLogitEpsilon);
  return std::log(p / (1.f - p));
}

float GabUToSum(float u) {
  const float p = 1.f / (1.f + std::exp(-u));
  return kGabSumMin + p * kGabSumSpan;
}

float GabUnitStepU() {
  static const float kStep = GabSumToU(kGabSumDef) -
                           GabSumToU((kGabSumDef + kGabSumMin) * 0.5f);
  return kStep;
}

void GabRescaleWeightsToSum(float w1, float w2, float s_new, float* o1,
                            float* o2) {
  const float s_old = w1 + w2;
  if (std::abs(s_old) < 1e-20f) {
    const float inv = 1.f / kGabSumDef;
    *o1 = kGabDef1 * inv * s_new;
    *o2 = kGabDef2 * inv * s_new;
    return;
  }
  const float scale = s_new / s_old;
  *o1 = w1 * scale;
  *o2 = w2 * scale;
}

// If all six weights match implicit encoder defaults within tolerance, store as
// gab on + gab_custom off (avoids F16 / logit drift breaking blur↔sharpen).
void MaybeSnapGabToImplicitDefault(ParsedRestorationFilter* rf) {
  if (!rf->gab || !rf->gab_custom) return;
  const auto near = [](float a, float b) {
    return std::abs(a - b) <= kGabSnapToImplicitEps;
  };
  if (near(rf->gab_x_weight1, kGabDef1) && near(rf->gab_x_weight2, kGabDef2) &&
      near(rf->gab_y_weight1, kGabDef1) && near(rf->gab_y_weight2, kGabDef2) &&
      near(rf->gab_b_weight1, kGabDef1) && near(rf->gab_b_weight2, kGabDef2)) {
    rf->gab_custom = false;
  }
}

// Decoder-effective neighbor weights: gab off → zeros; gab on implicit default
// → libjxl defaults (kGabDef*); custom → stored values.
void EffectiveGabWeights(const ParsedRestorationFilter& rf, float w1_out[3],
                         float w2_out[3]) {
  if (!rf.gab) {
    for (int c = 0; c < 3; ++c) {
      w1_out[c] = 0.f;
      w2_out[c] = 0.f;
    }
    return;
  }
  if (!rf.gab_custom) {
    for (int c = 0; c < 3; ++c) {
      w1_out[c] = kGabDef1;
      w2_out[c] = kGabDef2;
    }
    return;
  }
  w1_out[0] = rf.gab_x_weight1;
  w2_out[0] = rf.gab_x_weight2;
  w1_out[1] = rf.gab_y_weight1;
  w2_out[1] = rf.gab_y_weight2;
  w1_out[2] = rf.gab_b_weight1;
  w2_out[2] = rf.gab_b_weight2;
}

}  // namespace

std::string LoopFilterBundleSpec(const ParsedRestorationFilter& rf,
                                 bool modular_frame) {
  if (rf.all_default) return "default";
  BitWriter bw;
  if (!WriteParsedRestorationFilter(bw, modular_frame, rf)) return "";
  bw.ZeroPadToByte();
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  for (uint8_t b : bw.TakeBytes()) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 15]);
  }
  return out;
}

bool ParseLoopFilterSpec(const char* s, LoopFilterSpec* out) {
  *out = LoopFilterSpec();
  if (strcmp(s, "default") == 0) return true;
  const size_t n = strlen(s);
  if (n == 0 || n % 2 != 0) return false;
  out->all_default = false;
  for (size_t i = 0; i < n; i += 2) {
    int v = 0;
    for (size_t k = i; k < i + 2; ++k) {
      const char c = static_cast<char>(tolower(static_cast<unsigned char>(s[k])));
      if (c >= '0' && c <= '9') {
        v = v * 16 + (c - '0');
      } else if (c >= 'a' && c <= 'f') {
        v = v * 16 + (c - 'a' + 10);
      } else {
        return false;
      }
    }
    out->bundle.push_back(static_cast<uint8_t>(v));
  }
  return true;
}

bool ApplySetLoopFilter(ParsedCodestream* cs,
                        const std::vector<LoopFilterChange>& changes,
                        const std::vector<size_t>* only_frames) {
  const auto apply = [&](size_t fi, const LoopFilterSpec& spec) -> bool {
    FrameHeader& fh = cs->frames[fi].frame;
    ParsedRestorationFilter rf;
    if (spec.all_default) {
      rf.all_default = true;
    } else {
      // Parsed per frame: which fields are present depends on its encoding.
      BitReader br(spec.bundle.data(), spec.bundle.size());
      if (!ReadParsedRestorationFilter(br, fh.encoding == kFrameEncModular,
                                       &rf) ||
          !br.ok()) {
        fprintf(stderr,
                "jxltran: --set-loop-filter: invalid loop filter bundle for "
                "frame %" PRIuS "\n",
                fi);
        return false;
      }
    }
    fh.restoration = rf;
    fh.rf_reencode = true;
    return true;
  };
  const auto has_loop_filter = [&](size_t fi) {
    const uint32_t ft = cs->frames[fi].frame.frame_type;
    return ft == kFrameTypeRegular || ft == kFrameTypeSkipProgressive;
  };
  // Every frame but an LF frame has a loop filter bundle; naming a reference-
  // only frame explicitly is how undo commands restore one that a frame type
  // change on the same pass turns back into a regular frame.
  const auto explicit_ok = [&](size_t fi) {
    return cs->frames[fi].frame.frame_type != kFrameTypeLF;
  };
  for (const LoopFilterChange& ch : changes) {
    if (ch.frame_index != static_cast<size_t>(-1)) {
      if (ch.frame_index >= cs->frames.size() ||
          !explicit_ok(ch.frame_index)) {
        fprintf(stderr,
                "jxltran: --set-loop-filter: frame %" PRIuS
                " does not exist or has no loop filter\n",
                ch.frame_index);
        return false;
      }
      if (!apply(ch.frame_index, ch.spec)) return false;
      continue;
    }
    for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
      if (only_frames != nullptr && !only_frames->empty() &&
          !std::binary_search(only_frames->begin(), only_frames->end(), fi)) {
        continue;
      }
      if (has_loop_filter(fi) && !apply(fi, ch.spec)) return false;
    }
  }
  return true;
}

bool ApplyGabArgs(ParsedCodestream* cs, const GabArgs& args,
                  const std::vector<size_t>* only_frames) {
  if (args.kind == GabArgs::Kind::kNone) return true;
  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };
  size_t applied = 0;
  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    FramedUnit& fu = cs->frames[fi];
    const uint32_t ft = fu.frame.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) {
      continue;
    }
    FrameHeader* fh = &fu.frame;
    if (fh->restoration.all_default) {
      // Only the all_default bit was read; loop-filter fields were not parsed.
      // Expand to the same decoder defaults as GabEffectiveWeights6 / --info
      // gab_effective (DefaultRestorationFilter: gab on, implicit weights).
      const bool modular = (fh->encoding == kFrameEncModular);
      fh->restoration = DefaultRestorationFilter(modular);
    }
    ParsedRestorationFilter* rf = &fh->restoration;
    if (args.kind == GabArgs::Kind::kCustom) {
      rf->all_default = false;
      rf->gab = true;
      rf->gab_custom = true;
      rf->gab_x_weight1 = args.custom[0];
      rf->gab_x_weight2 = args.custom[1];
      rf->gab_y_weight1 = args.custom[2];
      rf->gab_y_weight2 = args.custom[3];
      rf->gab_b_weight1 = args.custom[4];
      rf->gab_b_weight2 = args.custom[5];
    } else if (args.kind == GabArgs::Kind::kBlur ||
               args.kind == GabArgs::Kind::kSharpen) {
      float cur_w1[3], cur_w2[3];
      EffectiveGabWeights(*rf, cur_w1, cur_w2);
      const float step_u = GabUnitStepU();
      const float du =
          args.amount * step_u *
          ((args.kind == GabArgs::Kind::kBlur) ? 1.f : -1.f);
      float w1[3];
      float w2[3];
      for (int c = 0; c < 3; ++c) {
        const float s = cur_w1[c] + cur_w2[c];
        float u = GabSumToU(s);
        u += du;
        const float s_new = GabClampSum(GabUToSum(u));
        GabRescaleWeightsToSum(cur_w1[c], cur_w2[c], s_new, &w1[c], &w2[c]);
      }
      SetStandardGab(rf, w1, w2);
    }
    MaybeSnapGabToImplicitDefault(rf);
    if (!GabRfOk(*rf)) {
      fprintf(stderr,
              "jxltran: Gaborish kernel is near-singular: require "
              "|1+4*(weight1+weight2)| >= 1e-8 per XYB channel (same as libjxl "
              "decode). Reduce --gab-sharpen / --gab-blur or adjust "
              "--gab-weights.\n");
      return false;
    }
    fh->rf_reencode = true;
    ++applied;
  }
  if (applied == 0) {
    fprintf(stderr,
            "jxltran: no regular or skip-progressive frames to edit (only LF "
            "or reference-only frames).\n");
    return false;
  }
  return true;
}

bool ApplyEpfIters(ParsedCodestream* cs, uint32_t epf_iters,
                   const std::vector<size_t>* only_frames) {
  epf_iters &= 3u;
  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };
  size_t applied = 0;
  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    FramedUnit& fu = cs->frames[fi];
    const uint32_t ft = fu.frame.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) {
      continue;
    }
    FrameHeader* fh = &fu.frame;
    if (fh->restoration.all_default) {
      const bool modular = (fh->encoding == kFrameEncModular);
      fh->restoration = DefaultRestorationFilter(modular);
    }
    ParsedRestorationFilter* rf = &fh->restoration;
    rf->all_default = false;
    rf->epf_iters = epf_iters;
    if (fh->encoding == kFrameEncModular && epf_iters > 0) {
      if (rf->epf_sigma_for_modular < 1e-8f) {
        rf->epf_sigma_for_modular = 1.f;
      }
    }
    fh->rf_reencode = true;
    ++applied;
  }
  if (applied == 0) {
    fprintf(stderr,
            "jxltran: no regular or skip-progressive frames to edit (only LF "
            "or reference-only frames).\n");
    return false;
  }
  return true;
}

// lib/jxl/loop_filter.cc VisitFields defaults for the EPF sigma bundle.
constexpr float kEpfQuantMulImplicit = 0.46f;
constexpr float kEpfSigmaModularImplicit = 1.0f;
constexpr float kEpfPass0SigmaDefault = 0.9f;
constexpr float kEpfPass2SigmaDefault = 6.5f;
constexpr float kEpfBorderSadDefault = 2.f / 3.f;
constexpr float kEpfAmpSnapEps = 1.5e-4f;

void MaybeSnapEpfAmplitudeDefaults(bool modular, ParsedRestorationFilter* rf) {
  if (rf->epf_iters == 0) return;
  if (modular) {
    if (std::abs(rf->epf_sigma_for_modular - kEpfSigmaModularImplicit) <=
        kEpfAmpSnapEps) {
      rf->epf_sigma_for_modular = kEpfSigmaModularImplicit;
    }
    if (!rf->epf_sigma_custom) return;
    const auto near = [](float a, float b) {
      return std::abs(a - b) <= kEpfAmpSnapEps;
    };
    if (near(rf->epf_pass0_sigma_scale, kEpfPass0SigmaDefault) &&
        near(rf->epf_pass2_sigma_scale, kEpfPass2SigmaDefault) &&
        near(rf->epf_border_sad_mul, kEpfBorderSadDefault) &&
        near(rf->epf_sigma_for_modular, kEpfSigmaModularImplicit)) {
      rf->epf_sigma_custom = false;
    }
    return;
  }
  if (!rf->epf_sigma_custom) return;
  const auto near = [](float a, float b) {
    return std::abs(a - b) <= kEpfAmpSnapEps;
  };
  if (near(rf->epf_quant_mul, kEpfQuantMulImplicit) &&
      near(rf->epf_pass0_sigma_scale, kEpfPass0SigmaDefault) &&
      near(rf->epf_pass2_sigma_scale, kEpfPass2SigmaDefault) &&
      near(rf->epf_border_sad_mul, kEpfBorderSadDefault)) {
    rf->epf_sigma_custom = false;
  }
}

bool ApplyEpfAmplitudeScale(ParsedCodestream* cs, float factor,
                            const std::vector<size_t>* only_frames) {
  if (!(factor > 0.f) || !std::isfinite(factor)) {
    fprintf(stderr,
            "jxltran: --set-epf-amplitude-scale expects a positive finite "
            "float\n");
    return false;
  }
  if (factor == 1.f) return true;

  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };
  size_t applied = 0;
  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    FramedUnit& fu = cs->frames[fi];
    const uint32_t ft = fu.frame.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) {
      continue;
    }
    FrameHeader* fh = &fu.frame;
    if (fh->restoration.all_default) {
      const bool modular = (fh->encoding == kFrameEncModular);
      fh->restoration = DefaultRestorationFilter(modular);
    }
    ParsedRestorationFilter* rf = &fh->restoration;
    const uint32_t iters = std::min(3u, rf->epf_iters);
    if (iters == 0) continue;

    const bool modular = (fh->encoding == kFrameEncModular);
    rf->all_default = false;

    if (modular) {
      const float s = rf->epf_sigma_for_modular * factor;
      if (!(s > 1e-8f) || !std::isfinite(s)) {
        fprintf(stderr,
                "jxltran: --set-epf-amplitude-scale produced an invalid "
                "epf_sigma_for_modular for frame %" PRIuS "\n",
                fi);
        return false;
      }
      rf->epf_sigma_for_modular = s;
      MaybeSnapEpfAmplitudeDefaults(true, rf);
    } else {
      const float base =
          rf->epf_sigma_custom ? rf->epf_quant_mul : kEpfQuantMulImplicit;
      const float new_q = base * factor;
      if (!(new_q > 0.f) || !std::isfinite(new_q)) {
        fprintf(stderr,
                "jxltran: --set-epf-amplitude-scale produced an invalid "
                "epf_quant_mul for frame %" PRIuS "\n",
                fi);
        return false;
      }
      if (!rf->epf_sigma_custom) {
        rf->epf_pass0_sigma_scale = kEpfPass0SigmaDefault;
        rf->epf_pass2_sigma_scale = kEpfPass2SigmaDefault;
        rf->epf_border_sad_mul = kEpfBorderSadDefault;
      }
      rf->epf_sigma_custom = true;
      rf->epf_quant_mul = new_q;
      MaybeSnapEpfAmplitudeDefaults(false, rf);
    }

    fh->rf_reencode = true;
    ++applied;
  }
  if (applied == 0) {
    fprintf(stderr,
            "jxltran: --set-epf-amplitude-scale: no frames with EPF enabled "
            "(epf_iters==0 on all edited frames, or only LF / "
            "reference-only).\n");
    return false;
  }
  return true;
}

bool EpfEffectiveAmplitudeForInfo(bool modular_encoding,
                                  bool restoration_all_default,
                                  const ParsedRestorationFilter& rf,
                                  float* out_amp) {
  ParsedRestorationFilter eff = rf;
  if (restoration_all_default) {
    eff = DefaultRestorationFilter(modular_encoding);
  }
  const uint32_t it = std::min(3u, eff.epf_iters);
  if (it == 0) return false;
  if (modular_encoding) {
    *out_amp = eff.epf_sigma_for_modular;
  } else if (!eff.epf_sigma_custom) {
    *out_amp = kEpfQuantMulImplicit;
  } else {
    *out_amp = eff.epf_quant_mul;
  }
  return true;
}

static void FillEpfSharpLutMixed(float uniformity,
                                 std::array<float, kEpfSharpEntries>* out) {
  for (int i = 0; i < kEpfSharpEntries; ++i) {
    const float d = static_cast<float>(i) / 7.f;
    (*out)[static_cast<size_t>(i)] = (1.f - uniformity) * d + uniformity;
  }
}

static void MaybeSnapEpfSharpLutToImplicitRamp(ParsedRestorationFilter* rf) {
  if (!rf->epf_sharp_custom || rf->epf_iters == 0) return;
  for (int i = 0; i < kEpfSharpEntries; ++i) {
    const float d = static_cast<float>(i) / 7.f;
    if (std::abs(rf->epf_sharp_lut[static_cast<size_t>(i)] - d) > 1.5e-4f) {
      return;
    }
  }
  rf->epf_sharp_custom = false;
}

bool ApplyEpfSharpUniformity(ParsedCodestream* cs, float uniformity,
                             const std::vector<size_t>* only_frames,
                             bool* out_changed) {
  bool changed = false;
  if (out_changed != nullptr) *out_changed = false;
  if (!std::isfinite(uniformity) || uniformity < 0.f || uniformity > 1.f) {
    fprintf(stderr,
            "jxltran: --set-epf-uniformity expects a float in [0,1]\n");
    return false;
  }
  constexpr float kEps = 1e-6f;
  float u = uniformity;
  if (u <= kEps) u = 0.f;
  if (u + kEps >= 1.f) u = 1.f;

  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };

  size_t eligible = 0;
  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    FramedUnit& fu = cs->frames[fi];
    const uint32_t ft = fu.frame.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) {
      continue;
    }
    FrameHeader* fh = &fu.frame;
    if (fh->encoding == kFrameEncModular) {
      continue;
    }
    if (fh->restoration.all_default) {
      fh->restoration = DefaultRestorationFilter(false);
    }
    ParsedRestorationFilter* rf = &fh->restoration;
    const uint32_t iters = std::min(3u, rf->epf_iters);
    if (iters == 0) continue;
    ++eligible;

    rf->all_default = false;
    if (u == 0.f) {
      if (rf->epf_sharp_custom) {
        rf->epf_sharp_custom = false;
        fh->rf_reencode = true;
        changed = true;
      }
    } else {
      rf->epf_sharp_custom = true;
      FillEpfSharpLutMixed(u, &rf->epf_sharp_lut);
      MaybeSnapEpfSharpLutToImplicitRamp(rf);
      fh->rf_reencode = true;
      changed = true;
    }
  }

  if (out_changed != nullptr) *out_changed = changed;

  if (u > 0.f && eligible == 0) {
    fprintf(stderr,
            "jxltran: --set-epf-uniformity: no VarDCT frames with EPF "
            "(epf_iters==0 on all edited VarDCT frames, or only modular / LF / "
            "reference-only).\n");
    return false;
  }
  return true;
}

bool ApplyRestorationFilterExactRestore(ParsedCodestream* cs, size_t frame_index,
                                        const ParsedRestorationFilter& rf) {
  if (frame_index >= cs->frames.size()) return false;
  FramedUnit& fu = cs->frames[frame_index];
  const uint32_t ft = fu.frame.frame_type;
  if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) return false;
  fu.frame.restoration = rf;
  fu.frame.rf_reencode = true;
  return true;
}

float EpfSharpUniformityForInfo(bool restoration_all_default,
                                const ParsedRestorationFilter& rf) {
  ParsedRestorationFilter eff = rf;
  if (restoration_all_default) {
    eff = DefaultRestorationFilter(false);
  }
  if (eff.epf_iters == 0) return 0.f;
  if (!eff.epf_sharp_custom) return 0.f;
  const float t = eff.epf_sharp_lut[0];
  if (t < 0.f) return 0.f;
  if (t > 1.f) return 1.f;
  return t;
}

namespace {

bool LogicalSection0BodyByteOffset(const FramedUnit& fu, size_t* out_bytes) {
  if (fu.toc_decoded_sizes.empty()) return false;
  if (fu.toc_perm.empty()) {
    *out_bytes = 0;
    return true;
  }
  for (size_t p = 0; p < fu.toc_perm.size(); ++p) {
    if (fu.toc_perm[p] == 0) {
      size_t off = 0;
      for (size_t q = 0; q < p; ++q) {
        if (q >= fu.toc_decoded_sizes.size()) return false;
        off += fu.toc_decoded_sizes[q];
      }
      *out_bytes = off;
      return true;
    }
  }
  return false;
}

// Stream-order TOC slot s carries logical section perm[s]; lf_global is logical 0.
static bool PhysicalStreamIndexForLogical0(const FramedUnit& fu, size_t* p0) {
  if (fu.toc_decoded_sizes.empty()) return false;
  if (fu.toc_perm.empty()) {
    *p0 = 0;
    return true;
  }
  for (size_t p = 0; p < fu.toc_perm.size(); ++p) {
    if (fu.toc_perm[p] == 0) {
      *p0 = p;
      return true;
    }
  }
  return false;
}

static bool LfGlobalSection0BitLength(const FramedUnit& fu, size_t* bits) {
  if (fu.toc_decoded_sizes.empty()) return false;
  size_t p0 = 0;
  if (!PhysicalStreamIndexForLogical0(fu, &p0)) return false;
  *bits = static_cast<size_t>(fu.toc_decoded_sizes[p0]) * 8u;
  return true;
}

// Bit length of LF-global physical chunk0 after a spline splice — must match
// WriteCodestream's |c0_payload_bits| (simple TOC path, no permutation).
static bool SplineEditLfChunk0SplicePayloadBits(const FramedUnit& fu,
                                               size_t* payload_bits_out) {
  const size_t frame_bit_base = fu.original_frame_byte_offset * 8;
  const size_t a0 = frame_bit_base + fu.toc_start_bit + fu.toc_bit_length;
  const int64_t delta_bits = fu.spline_edit_delta_bits;
  if (delta_bits % 8 != 0) {
    return false;
  }
  const int64_t lf_chunk0_extra_bits =
      (fu.photon_noise_edit
           ? static_cast<int64_t>(fu.photon_noise_delta_bytes) * 8
           : 0) +
      (fu.lf_global_dc_quant_edit
           ? static_cast<int64_t>(fu.lf_global_dc_quant_delta_bytes) * 8
           : 0) +
      (fu.lf_global_quantizer_edit
           ? static_cast<int64_t>(fu.lf_global_quantizer_delta_bytes) * 8
           : 0);
  const size_t old_body_bits = static_cast<size_t>(
      static_cast<int64_t>(fu.body_bit_length) - delta_bits - lf_chunk0_extra_bits);
  const size_t body_end_orig = a0 + old_body_bits;
  const size_t s0 = fu.lf_global_spline_region_abs_start_bit;
  const size_t s1 = fu.lf_global_spline_region_abs_end_bit;
  if (s1 < s0 || s1 > body_end_orig) {
    return false;
  }
  size_t p0 = 0;
  if (!PhysicalStreamIndexForLogical0(fu, &p0) || p0 >= fu.toc_decoded_sizes.size()) {
    return false;
  }
  const int64_t dbytes = delta_bits / 8;
  const int64_t lf_extra_db =
      (fu.photon_noise_edit ? static_cast<int64_t>(fu.photon_noise_delta_bytes)
                            : 0) +
      (fu.lf_global_dc_quant_edit
           ? static_cast<int64_t>(fu.lf_global_dc_quant_delta_bytes)
           : 0) +
      (fu.lf_global_quantizer_edit
           ? static_cast<int64_t>(fu.lf_global_quantizer_delta_bytes)
           : 0);
  const int64_t new_c0_bytes = static_cast<int64_t>(fu.toc_decoded_sizes[p0]);
  const int64_t old_c0_bytes_i = new_c0_bytes - dbytes - lf_extra_db;
  if (old_c0_bytes_i < 0 ||
      old_c0_bytes_i > static_cast<int64_t>(UINT32_MAX)) {
    return false;
  }
  // Section-relative, so this also holds when section 0 is not the first
  // stream slot of the source body (TOC permutation stripped on this pass).
  const size_t old_c0_bits =
      static_cast<size_t>(static_cast<uint32_t>(old_c0_bytes_i)) * 8u;
  const size_t r0 = fu.lf_global_spline_rel_start_bit;
  const size_t r1 = fu.lf_global_spline_rel_end_bit;
  if (r1 < r0 || r1 > old_c0_bits) {
    return false;
  }
  *payload_bits_out = r0 + fu.spline_edit_new_mid_bits + (old_c0_bits - r1);
  return true;
}

// If TOC chunk0 is smaller than the splice payload, grow delta / TOC / body in
// lockstep (whole bytes) so WriteCodestream will not fail with
// "new LF-global section too small". Only for the non-permuted TOC spline path.
static bool EnsureSplineEditLfChunk0Budget(FramedUnit* fu) {
  if (fu->toc_perm.empty() == false) {
    return true;
  }
  size_t payload = 0;
  if (!SplineEditLfChunk0SplicePayloadBits(*fu, &payload)) {
    return false;
  }
  size_t budget = 0;
  if (!LfGlobalSection0BitLength(*fu, &budget)) {
    return true;
  }
  // |payload| is the spline splice before the photon noise / LF quantizer
  // splices, so compare it with the section size before those (as
  // WriteCodestream does): e.g. a photon noise removal on the same pass has
  // already taken its 10 bytes off the TOC size.
  const int64_t lf_extra_bytes =
      (fu->photon_noise_edit
           ? static_cast<int64_t>(fu->photon_noise_delta_bytes)
           : 0) +
      (fu->lf_global_dc_quant_edit
           ? static_cast<int64_t>(fu->lf_global_dc_quant_delta_bytes)
           : 0) +
      (fu->lf_global_quantizer_edit
           ? static_cast<int64_t>(fu->lf_global_quantizer_delta_bytes)
           : 0);
  const int64_t spline_budget =
      static_cast<int64_t>(budget) - lf_extra_bytes * 8;
  if (spline_budget < 0) return false;
  budget = static_cast<size_t>(spline_budget);
  if (budget >= payload) {
    return true;
  }
  const size_t deficit = payload - budget;
  const int64_t add_bits = static_cast<int64_t>(((deficit + 7u) / 8u) * 8u);
  fu->spline_edit_delta_bits += add_bits;
  fu->body_bit_length = static_cast<size_t>(
      static_cast<int64_t>(fu->body_bit_length) + add_bits);
  size_t p0 = 0;
  if (!PhysicalStreamIndexForLogical0(*fu, &p0)) {
    return false;
  }
  const int64_t nb =
      static_cast<int64_t>(fu->toc_decoded_sizes[p0]) + add_bits / 8;
  if (nb < 0 || nb > static_cast<int64_t>(UINT32_MAX)) {
    return false;
  }
  fu->toc_decoded_sizes[p0] = static_cast<uint32_t>(nb);
  return true;
}

enum class PhotonNoiseFrameOp { kRemove, kReplaceBytes, kInsertBytes };

// |insert_allow_empty_lut|: when true, skips NoiseLutHasAny before insert (lossless
// undo restoring verbatim prior bytes).
static bool PhotonNoiseApplyToFrame(ParsedCodestream* cs, size_t fi,
                                    PhotonNoiseFrameOp op,
                                    const std::array<uint8_t, 10>& bytes,
                                    bool insert_allow_empty_lut) {
  FramedUnit& fu = cs->frames[fi];
  fu.photon_noise_edit = false;
  fu.photon_noise_delta_bytes = 0;
  fu.photon_noise_patch_abs_bit = 0;
  fu.photon_noise_new_bytes.fill(0);
  fu.photon_noise_toc_reencode = false;

  FrameHeader* fh = &fu.frame;
  const uint32_t canvas_w = cs->image.size.width;
  const uint32_t canvas_h = cs->image.size.height;
  const uint32_t ft = fh->frame_type;
  if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) {
    return true;
  }
  if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) {
    return true;
  }

  size_t sec0_bytes = 0;
  if (!LogicalSection0BodyByteOffset(fu, &sec0_bytes)) {
    fprintf(stderr, "jxltran: photon noise: invalid TOC permutation\n");
    return false;
  }

  const size_t xsize_px = fh->have_crop ? fh->crop_width : canvas_w;
  const size_t ysize_px = fh->have_crop ? fh->crop_height : canvas_h;
  if (xsize_px == 0 || ysize_px == 0) {
    fprintf(stderr, "jxltran: photon noise: invalid frame dimensions\n");
    return false;
  }

  const size_t frame_bit0 = fu.original_frame_byte_offset * 8;
  const size_t body0 = frame_bit0 + fu.toc_start_bit + fu.toc_bit_length;

  size_t patch_abs = body0 + sec0_bytes * 8;
  if (fu.lf_global_noise_lut_abs_valid) {
    patch_abs = fu.lf_global_noise_lut_abs_bit;
  } else if ((fh->flags & kFrameFlagPatches) != 0 ||
             (fh->flags & kFrameFlagSplines) != 0) {
    fprintf(stderr,
            "jxltran: photon noise: could not parse DC-global prefix "
            "(patches/splines); noise LUT position is unknown.\n");
    return false;
  }

  const bool had_noise = (fh->flags & kFrameFlagNoise) != 0;

  size_t s0_bits = 0;
  if (!LfGlobalSection0BitLength(fu, &s0_bits)) {
    fprintf(stderr, "jxltran: photon noise: missing TOC sizes for DC global\n");
    return false;
  }
  const size_t noise_rel =
      fu.lf_global_noise_lut_abs_valid ? fu.lf_global_noise_lut_rel_bit : 0;

  if (op == PhotonNoiseFrameOp::kRemove) {
    if (!had_noise) {
      return true;
    }
    if (noise_rel + 80 > s0_bits) {
      fprintf(stderr,
              "jxltran: photon noise: noise LUT extends past DC-global section\n");
      return false;
    }
    fh->flags &= ~kFrameFlagNoise;
    fh->all_default = false;
    fu.photon_noise_edit = true;
    fu.photon_noise_delta_bytes = -10;
    fu.photon_noise_patch_abs_bit = patch_abs;
    fu.photon_noise_toc_reencode = true;
    if (!fu.toc_decoded_sizes.empty()) {
      size_t p0 = 0;
      if (!PhysicalStreamIndexForLogical0(fu, &p0)) {
        fprintf(stderr, "jxltran: photon noise: invalid TOC permutation\n");
        return false;
      }
      const uint32_t s0 = fu.toc_decoded_sizes[p0];
      if (s0 < 10u) {
        fprintf(stderr,
                "jxltran: photon noise: DC global section too small to remove "
                "noise\n");
        return false;
      }
      fu.toc_decoded_sizes[p0] = s0 - 10u;
    }
    fu.body_bit_length -= 80;
    return true;
  }

  std::array<float, kNoiseLutPoints> dec{};
  if (!DecodeNoiseLutBits(bytes, &dec)) {
    fprintf(stderr, "jxltran: photon noise: invalid 80-bit LUT encoding\n");
    return false;
  }
  if (op == PhotonNoiseFrameOp::kInsertBytes) {
    if (!insert_allow_empty_lut && !NoiseLutHasAny(dec)) {
      return true;
    }
  } else if (op == PhotonNoiseFrameOp::kReplaceBytes) {
    if (!NoiseLutHasAny(dec)) {
      return PhotonNoiseApplyToFrame(cs, fi, PhotonNoiseFrameOp::kRemove, bytes,
                                     false);
    }
  }

  fu.photon_noise_new_bytes = bytes;

  if (op == PhotonNoiseFrameOp::kReplaceBytes) {
    if (!had_noise) {
      fprintf(stderr,
              "jxltran: photon noise: internal error (replace without prior noise)\n");
      return false;
    }
    if (noise_rel + 80 > s0_bits) {
      fprintf(stderr,
              "jxltran: photon noise: noise LUT extends past DC-global section\n");
      return false;
    }
    fh->flags |= kFrameFlagNoise;
    fh->all_default = false;
    fu.photon_noise_edit = true;
    fu.photon_noise_delta_bytes = 0;
    fu.photon_noise_patch_abs_bit = patch_abs;
    fu.photon_noise_toc_reencode = false;
    return true;
  }

  // kInsertBytes
  if (had_noise) {
    fprintf(stderr,
            "jxltran: photon noise: internal error (insert while noise flag set)\n");
    return false;
  }
  if (noise_rel > s0_bits) {
    fprintf(stderr,
            "jxltran: photon noise: noise insert point past DC-global section\n");
    return false;
  }

  fh->flags |= kFrameFlagNoise;
  fh->all_default = false;
  fu.photon_noise_edit = true;
  fu.photon_noise_delta_bytes = 10;
  fu.photon_noise_patch_abs_bit = patch_abs;
  fu.photon_noise_toc_reencode = true;
  if (!fu.toc_decoded_sizes.empty()) {
    size_t p0 = 0;
    if (!PhysicalStreamIndexForLogical0(fu, &p0)) {
      fprintf(stderr, "jxltran: photon noise: invalid TOC permutation\n");
      return false;
    }
    fu.toc_decoded_sizes[p0] += 10u;
  }
  fu.body_bit_length += 80;
  return true;
}

static constexpr float kLfDcQuantWireDefault[3] = {1.0f / 32.0f, 1.0f / 4.0f,
                                                  1.0f / 2.0f};
// Decoder rejects non-positive LF dequant after ×1/128; keep a margin in wire
// space (pre-scale F16 domain).
static constexpr float kLfDcQuantWireMinPositive = 1e-12f;

static bool PackLfDcQuantNewRegion49(const uint16_t wire_bits[3],
                                     std::vector<uint8_t>* out_bytes,
                                     size_t* out_bit_len) {
  BitWriter bw;
  bw.WriteBits(1, 0);
  for (int c = 0; c < 3; ++c) {
    bw.WriteF16(wire_bits[c]);
  }
  *out_bit_len = bw.bit_pos();
  *out_bytes = bw.TakeBytes();
  return *out_bit_len == 49;
}

}  // namespace

bool ApplyPhotonNoiseIso(ParsedCodestream* cs, bool change, float iso,
                         const std::vector<size_t>* only_frames) {
  if (!change) return true;

  const uint32_t canvas_w = cs->image.size.width;
  const uint32_t canvas_h = cs->image.size.height;

  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };

  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    FramedUnit& fu = cs->frames[fi];
    FrameHeader* fh = &fu.frame;
    const uint32_t ft = fh->frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) {
      continue;
    }
    if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) {
      continue;
    }

    size_t sec0_bytes = 0;
    if (!LogicalSection0BodyByteOffset(fu, &sec0_bytes)) {
      fprintf(stderr, "jxltran: photon noise: invalid TOC permutation\n");
      return false;
    }

    const size_t xsize_px = fh->have_crop ? fh->crop_width : canvas_w;
    const size_t ysize_px = fh->have_crop ? fh->crop_height : canvas_h;
    if (xsize_px == 0 || ysize_px == 0) {
      fprintf(stderr, "jxltran: photon noise: invalid frame dimensions\n");
      return false;
    }

    if (iso <= 0.f) {
      if (!PhotonNoiseApplyToFrame(cs, fi, PhotonNoiseFrameOp::kRemove,
                                   fu.photon_noise_new_bytes, false)) {
        return false;
      }
      continue;
    }

    std::array<float, kNoiseLutPoints> lut{};
    SimulatePhotonNoise(xsize_px, ysize_px, iso, &lut);
    if (!NoiseLutHasAny(lut)) {
      if (!PhotonNoiseApplyToFrame(cs, fi, PhotonNoiseFrameOp::kRemove,
                                   fu.photon_noise_new_bytes, false)) {
        return false;
      }
      continue;
    }

    std::array<uint8_t, 10> enc{};
    EncodeNoiseLutBits(lut, &enc);
    const bool had_noise = (fh->flags & kFrameFlagNoise) != 0;
    if (had_noise) {
      if (!PhotonNoiseApplyToFrame(cs, fi, PhotonNoiseFrameOp::kReplaceBytes, enc,
                                   false)) {
        return false;
      }
    } else {
      if (!PhotonNoiseApplyToFrame(cs, fi, PhotonNoiseFrameOp::kInsertBytes, enc,
                                   false)) {
        return false;
      }
    }
  }

  return true;
}

bool ApplyPhotonNoiseUndo(ParsedCodestream* cs, const PhotonNoiseUndoSpec& spec) {
  if (spec.frame_index >= cs->frames.size()) return false;
  switch (spec.forward_kind) {
    case PhotonNoiseForwardKind::kInsert: {
      std::array<uint8_t, 10> dummy{};
      return PhotonNoiseApplyToFrame(cs, spec.frame_index,
                                     PhotonNoiseFrameOp::kRemove, dummy, false);
    }
    case PhotonNoiseForwardKind::kRemove:
      return PhotonNoiseApplyToFrame(cs, spec.frame_index,
                                     PhotonNoiseFrameOp::kInsertBytes,
                                     spec.prior_bytes, true);
    case PhotonNoiseForwardKind::kReplace:
      return PhotonNoiseApplyToFrame(cs, spec.frame_index,
                                     PhotonNoiseFrameOp::kReplaceBytes,
                                     spec.prior_bytes, false);
    default:
      return false;
  }
}

static bool PhotonWeightsSpecIsHex20(const char* s) {
  if (s == nullptr) return false;
  size_t n = 0;
  for (const char* p = s; *p; ++p) {
    if (*p == ' ' || *p == '\t') continue;
    ++n;
  }
  if (n != 20) return false;
  for (const char* p = s; *p; ++p) {
    if (*p == ' ' || *p == '\t') continue;
    if (!std::isxdigit(static_cast<unsigned char>(*p))) return false;
  }
  return true;
}

static bool ParsePhotonWeightsHex20(const char* s,
                                    std::array<uint8_t, 10>* out) {
  int nibble = -1;
  size_t j = 0;
  for (const char* p = s; *p; ++p) {
    if (*p == ' ' || *p == '\t') continue;
    int v = -1;
    if (*p >= '0' && *p <= '9') v = *p - '0';
    else if (*p >= 'a' && *p <= 'f') v = 10 + (*p - 'a');
    else if (*p >= 'A' && *p <= 'F') v = 10 + (*p - 'A');
    else return false;
    if (nibble < 0) {
      nibble = v;
    } else {
      if (j >= 10) return false;
      (*out)[j++] = static_cast<uint8_t>((nibble << 4) | v);
      nibble = -1;
    }
  }
  if (nibble >= 0) return false;
  return j == 10;
}

bool ApplyPhotonNoiseWeights(ParsedCodestream* cs, bool change,
                             const char* weights_spec,
                             const std::vector<size_t>* only_frames) {
  if (!change) return true;
  if (weights_spec == nullptr || weights_spec[0] == '\0') {
    fprintf(stderr, "jxltran: --set-photon-noise-weights: empty value\n");
    return false;
  }

  std::array<uint8_t, 10> enc{};
  if (PhotonWeightsSpecIsHex20(weights_spec)) {
    if (!ParsePhotonWeightsHex20(weights_spec, &enc)) {
      fprintf(stderr,
              "jxltran: --set-photon-noise-weights: invalid 20-hex-digit payload "
              "'%s'\n",
              weights_spec);
      return false;
    }
  } else {
    std::array<float, kNoiseLutPoints> lut{};
    const int n = std::sscanf(
        weights_spec, "%f,%f,%f,%f,%f,%f,%f,%f", &lut[0], &lut[1], &lut[2],
        &lut[3], &lut[4], &lut[5], &lut[6], &lut[7]);
    if (n != 8) {
      fprintf(stderr,
              "jxltran: --set-photon-noise-weights expects eight comma-separated "
              "floats or 20 hex digits (verbatim 10-byte LUT), got '%s'\n",
              weights_spec);
      return false;
    }
    if (!NoiseLutHasAny(lut)) {
      const auto want_frame = [&](size_t idx) -> bool {
        if (only_frames == nullptr || only_frames->empty()) return true;
        return std::binary_search(only_frames->begin(), only_frames->end(),
                                  idx);
      };
      for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
        if (!want_frame(fi)) continue;
        const FrameHeader& fh = cs->frames[fi].frame;
        const uint32_t ft = fh.frame_type;
        if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) continue;
        if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) continue;
        if ((fh.flags & kFrameFlagNoise) == 0) continue;
        if (!PhotonNoiseApplyToFrame(cs, fi, PhotonNoiseFrameOp::kRemove, enc,
                                     false)) {
          return false;
        }
      }
      return true;
    }
    EncodeNoiseLutBits(lut, &enc);
  }

  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };

  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    const FrameHeader& fh = cs->frames[fi].frame;
    const uint32_t ft = fh.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) continue;
    if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) continue;

    std::array<float, kNoiseLutPoints> dec{};
    if (!DecodeNoiseLutBits(enc, &dec)) {
      fprintf(stderr,
              "jxltran: --set-photon-noise-weights: invalid LUT encoding\n");
      return false;
    }
    const bool had_noise = (fh.flags & kFrameFlagNoise) != 0;
    if (!NoiseLutHasAny(dec)) {
      if (!PhotonNoiseApplyToFrame(cs, fi, PhotonNoiseFrameOp::kRemove, enc,
                                   false)) {
        return false;
      }
      continue;
    }
    if (had_noise) {
      if (!PhotonNoiseApplyToFrame(cs, fi, PhotonNoiseFrameOp::kReplaceBytes, enc,
                                   false)) {
        return false;
      }
    } else {
      if (!PhotonNoiseApplyToFrame(cs, fi, PhotonNoiseFrameOp::kInsertBytes, enc,
                                   false)) {
        return false;
      }
    }
  }

  return true;
}

// Re-encodes the LF channel dequantization bundle of |fu| (all-default 1-bit
// form, or explicit F16 |wire_bits|) and splices it into LF-global section 0.
static bool SpliceLfDcQuantBundle(FramedUnit& fu, size_t fi,
                                  bool implicit_default_wire,
                                  const uint16_t wire_bits[3],
                                  const char* opt) {
  std::vector<uint8_t> packed;
  size_t nbits = 0;
  const size_t old_len = fu.lf_global_dc_quant_rel_region_old_len_bits;
  if (implicit_default_wire) {
    // Match libjxl's compact bundle (ReadLfGlobalThroughNoise): a single 1
    // bit selects implicit defaults instead of 1 + 3×F16 explicit wire values.
    BitWriter bwb;
    bwb.WriteBits(1, 1);
    packed = bwb.TakeBytes();
    nbits = bwb.bit_pos();
  } else if (!PackLfDcQuantNewRegion49(wire_bits, &packed, &nbits)) {
    fprintf(stderr,
            "jxltran: %s: failed to encode LF dequant bundle "
            "(frame %" PRIuS ")\n",
            opt, fi);
    return false;
  }

  const int64_t bit_delta = static_cast<int64_t>(nbits) -
                            static_cast<int64_t>(old_len);
  const int64_t delta_bytes = bit_delta / 8;
  if (bit_delta != delta_bytes * 8) {
    fprintf(stderr,
            "jxltran: %s: internal bit delta error (frame %" PRIuS
            ")\n",
            opt, fi);
    return false;
  }

  size_t p0 = 0;
  if (fu.lf_global_dc_quant_edit && PhysicalStreamIndexForLogical0(fu, &p0) &&
      p0 < fu.toc_decoded_sizes.size()) {
    // A second edit of the same frame in this run (e.g. --lf-dc-quant-mul
    // and --saturation): sizes are relative to the original bundle.
    const int64_t prev = fu.lf_global_dc_quant_delta_bytes;
    fu.toc_decoded_sizes[p0] = static_cast<uint32_t>(
        static_cast<int64_t>(fu.toc_decoded_sizes[p0]) - prev);
    fu.body_bit_length = static_cast<size_t>(
        static_cast<int64_t>(fu.body_bit_length) - prev * 8);
    fu.lf_global_dc_quant_edit = false;
    fu.lf_global_dc_quant_delta_bytes = 0;
  }
  if (!PhysicalStreamIndexForLogical0(fu, &p0)) {
    fprintf(stderr,
            "jxltran: %s: invalid TOC (frame %" PRIuS ")\n",
            opt, fi);
    return false;
  }
  if (p0 >= fu.toc_decoded_sizes.size()) {
    fprintf(stderr,
            "jxltran: %s: TOC index out of range (frame %" PRIuS
            ")\n",
            opt, fi);
    return false;
  }
  const int64_t new_sz =
      static_cast<int64_t>(fu.toc_decoded_sizes[p0]) + delta_bytes;
  if (new_sz < 0 || new_sz > static_cast<int64_t>(UINT32_MAX)) {
    fprintf(stderr,
            "jxltran: %s: TOC section 0 size overflow (frame %" PRIuS
            ")\n",
            opt, fi);
    return false;
  }
  fu.toc_decoded_sizes[p0] = static_cast<uint32_t>(new_sz);
  const int64_t new_body =
      static_cast<int64_t>(fu.body_bit_length) + bit_delta;
  if (new_body < 0) {
    fprintf(stderr,
            "jxltran: %s: body length underflow (frame %" PRIuS
            ")\n",
            opt, fi);
    return false;
  }
  fu.body_bit_length = static_cast<size_t>(new_body);

  fu.lf_global_dc_quant_edit = true;
  fu.lf_global_dc_quant_delta_bytes = static_cast<int32_t>(delta_bytes);
  fu.lf_global_dc_quant_toc_reencode = (delta_bytes != 0);
  fu.lf_global_dc_quant_new_region_bits = std::move(packed);
  fu.lf_global_dc_quant_new_region_len_bits = nbits;
  fu.lf_global_dc_quant_all_default = implicit_default_wire;
  if (implicit_default_wire) {
    fu.lf_global_dc_quant_f16_bits.fill(0);
  } else {
    for (int c = 0; c < 3; ++c) {
      fu.lf_global_dc_quant_f16_bits[static_cast<size_t>(c)] = wire_bits[c];
    }
  }
  return true;
}

bool ApplyLfDcQuantMul(ParsedCodestream* cs, bool change, const float mul[3],
                       const std::vector<size_t>* only_frames) {
  if (!change) return true;

  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };

  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    FramedUnit& fu = cs->frames[fi];
    const FrameHeader& fh = fu.frame;
    const uint32_t ft = fh.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) continue;
    if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) continue;

    if (!fu.lf_global_dc_quant_parsed) {
      fprintf(stderr,
              "jxltran: --lf-dc-quant-mul: could not locate LF channel "
              "dequantization in frame %" PRIuS " (LF-global prefix parse failed "
              "or unsupported layout)\n",
              fi);
      return false;
    }
    if (fu.spline_edit) {
      fprintf(stderr,
              "jxltran: --lf-dc-quant-mul: cannot combine with spline edits on "
              "frame %" PRIuS "\n",
              fi);
      return false;
    }
    if (fu.toc_strip_perm_reorder || !fu.toc_body_stream_shuffle.empty()) {
      fprintf(stderr,
              "jxltran: --lf-dc-quant-mul: cannot combine with TOC strip / "
              "center-first shuffle on frame %" PRIuS "\n",
              fi);
      return false;
    }
    const size_t old_len = fu.lf_global_dc_quant_rel_region_old_len_bits;
    if (old_len != 1 && old_len != 49) {
      fprintf(stderr,
              "jxltran: --lf-dc-quant-mul: unexpected LF dequant bundle length "
              "%" PRIuS " bits in frame %" PRIuS "\n",
              old_len, fi);
      return false;
    }

    bool any_change = false;
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(mul[c])) {
        fprintf(stderr,
                "jxltran: --lf-dc-quant-mul: each factor must be a finite float\n");
        return false;
      }
      if (mul[c] <= 0.f) {
        fprintf(stderr,
                "jxltran: --lf-dc-quant-mul: each factor must be positive (decoder "
                "rejects non-positive LF dequant); got non-positive on channel "
                "%d (frame %" PRIuS ")\n",
                c, fi);
        return false;
      }
      if (std::fabs(mul[c] - 1.0f) > 1e-5f) any_change = true;
    }
    if (!any_change) {
      continue;
    }

    float wire[3];
    if (fu.lf_global_dc_quant_all_default) {
      for (int c = 0; c < 3; ++c) {
        wire[c] = static_cast<float>(
            static_cast<double>(kLfDcQuantWireDefault[c]) *
            static_cast<double>(mul[c]));
      }
    } else {
      for (int c = 0; c < 3; ++c) {
        const double base = static_cast<double>(F16BitsToFloat(
            fu.lf_global_dc_quant_f16_bits[static_cast<size_t>(c)]));
        wire[c] = static_cast<float>(base * static_cast<double>(mul[c]));
      }
    }
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(wire[c]) || wire[c] < kLfDcQuantWireMinPositive) {
        fprintf(stderr,
                "jxltran: --lf-dc-quant-mul: resulting channel %d wire value is "
                "non-finite or not positive (frame %" PRIuS ")\n",
                c, fi);
        return false;
      }
      // Snapping: after F16×float scaling, float×inverse may land slightly off
      // the implicit encoder defaults; collapse when indistinguishable in wire
      // space so we can re-encode the compact 1-bit all-default bundle.
      const float d = kLfDcQuantWireDefault[c];
      if (d > 0.f && std::abs(mul[c] - 1.f) > 1e-6f) {
        const float ratio = wire[c] / d;
        if (std::abs(ratio - 1.f) < 2e-3f) wire[c] = d;
      }
    }

    uint16_t wire_bits[3];
    for (int c = 0; c < 3; ++c) wire_bits[c] = FloatToF16Bits(wire[c]);
    const bool implicit_default_wire =
        wire_bits[0] == FloatToF16Bits(kLfDcQuantWireDefault[0]) &&
        wire_bits[1] == FloatToF16Bits(kLfDcQuantWireDefault[1]) &&
        wire_bits[2] == FloatToF16Bits(kLfDcQuantWireDefault[2]);
    if (!SpliceLfDcQuantBundle(fu, fi, implicit_default_wire, wire_bits,
                               "--lf-dc-quant-mul")) {
      return false;
    }
  }

  return true;
}

std::string LfDcQuantSpecOf(const FramedUnit& fu) {
  if (fu.lf_global_dc_quant_all_default) return "default";
  char buf[16];
  snprintf(buf, sizeof(buf), "%04x%04x%04x",
           static_cast<unsigned>(fu.lf_global_dc_quant_f16_bits[0]),
           static_cast<unsigned>(fu.lf_global_dc_quant_f16_bits[1]),
           static_cast<unsigned>(fu.lf_global_dc_quant_f16_bits[2]));
  return buf;
}

bool ParseLfDcQuantSpec(const char* s, LfDcQuantSpec* out) {
  *out = LfDcQuantSpec();
  if (strcmp(s, "default") == 0) return true;
  if (strlen(s) != 12) return false;
  out->all_default = false;
  for (int c = 0; c < 3; ++c) {
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char ch = static_cast<char>(
          tolower(static_cast<unsigned char>(s[c * 4 + k])));
      if (ch >= '0' && ch <= '9') {
        v = v * 16 + static_cast<uint32_t>(ch - '0');
      } else if (ch >= 'a' && ch <= 'f') {
        v = v * 16 + static_cast<uint32_t>(ch - 'a' + 10);
      } else {
        return false;
      }
    }
    // Sign bit set, infinity or NaN: the decoder rejects non-positive or
    // non-finite LF dequant.
    if ((v & 0x8000u) != 0 || (v & 0x7c00u) == 0x7c00u || v == 0) return false;
    out->f16[c] = static_cast<uint16_t>(v);
  }
  return true;
}

bool ApplySetLfDcQuant(ParsedCodestream* cs,
                       const std::vector<LfDcQuantChange>& changes,
                       const std::vector<size_t>* only_frames) {
  static const char kOpt[] = "--set-lf-dc-quant";
  const auto eligible = [&](size_t fi, bool explicit_frame) -> int {
    const FramedUnit& fu = cs->frames[fi];
    const uint32_t ft = fu.frame.frame_type;
    if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) {
      if (explicit_frame) {
        fprintf(stderr,
                "jxltran: %s: frame %" PRIuS
                " is not a regular / skip-progressive frame\n",
                kOpt, fi);
        return -1;
      }
      return 0;
    }
    if (!fu.lf_global_dc_quant_parsed) {
      fprintf(stderr,
              "jxltran: %s: could not locate LF channel dequantization in "
              "frame %" PRIuS "\n",
              kOpt, fi);
      return -1;
    }
    if (fu.spline_edit || fu.toc_strip_perm_reorder ||
        !fu.toc_body_stream_shuffle.empty() || fu.lf_global_dc_quant_edit) {
      fprintf(stderr,
              "jxltran: %s: cannot combine with spline edits, TOC strip / "
              "center-first shuffle or --lf-dc-quant-mul on frame %" PRIuS "\n",
              kOpt, fi);
      return -1;
    }
    const size_t old_len = fu.lf_global_dc_quant_rel_region_old_len_bits;
    if (old_len != 1 && old_len != 49) {
      fprintf(stderr,
              "jxltran: %s: unexpected LF dequant bundle length %" PRIuS
              " bits in frame %" PRIuS "\n",
              kOpt, old_len, fi);
      return -1;
    }
    return 1;
  };
  const auto apply = [&](size_t fi, const LfDcQuantSpec& spec) -> bool {
    FramedUnit& fu = cs->frames[fi];
    if (fu.lf_global_dc_quant_all_default == spec.all_default &&
        (spec.all_default ||
         (fu.lf_global_dc_quant_f16_bits[0] == spec.f16[0] &&
          fu.lf_global_dc_quant_f16_bits[1] == spec.f16[1] &&
          fu.lf_global_dc_quant_f16_bits[2] == spec.f16[2]))) {
      return true;
    }
    return SpliceLfDcQuantBundle(fu, fi, spec.all_default, spec.f16, kOpt);
  };
  std::vector<bool> done(cs->frames.size(), false);
  for (const LfDcQuantChange& ch : changes) {
    if (ch.frame_index == static_cast<size_t>(-1)) continue;
    if (ch.frame_index >= cs->frames.size()) {
      fprintf(stderr, "jxltran: %s: frame %" PRIuS " out of range\n", kOpt,
              ch.frame_index);
      return false;
    }
    if (done[ch.frame_index]) {
      fprintf(stderr, "jxltran: %s: frame %" PRIuS " given twice\n", kOpt,
              ch.frame_index);
      return false;
    }
    if (eligible(ch.frame_index, true) != 1) return false;
    if (!apply(ch.frame_index, ch.spec)) return false;
    done[ch.frame_index] = true;
  }
  for (const LfDcQuantChange& ch : changes) {
    if (ch.frame_index != static_cast<size_t>(-1)) continue;
    for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
      if (done[fi]) continue;
      if (only_frames != nullptr && !only_frames->empty() &&
          !std::binary_search(only_frames->begin(), only_frames->end(), fi)) {
        continue;
      }
      const int e = eligible(fi, false);
      if (e < 0) return false;
      if (e == 0) continue;
      if (!apply(fi, ch.spec)) return false;
      done[fi] = true;
    }
  }
  return true;
}

// U32() allows multiple selector encodings for the same value. When the
// quantizer bundle length change is a multiple of 8, prefer that encoding so
// LF-global chunk0 needs no extra tail zero-bit padding.
static bool U32SelectorFits(uint32_t value, const U32Dist& d) {
  switch (d.kind) {
    case U32Dist::kImm:
      return value == d.p;
    case U32Dist::kBits:
      return (d.n >= 32u || value < (1u << d.n));
    case U32Dist::kBitsOffset:
      return (value >= d.p &&
              (d.n >= 32u || value - d.p < (1u << d.n)));
  }
  return false;
}

static size_t U32SelectorTotalBits(const U32Dist& d) {
  switch (d.kind) {
    case U32Dist::kImm:
      return 2;
    case U32Dist::kBits:
    case U32Dist::kBitsOffset:
      return 2u + static_cast<size_t>(d.n);
  }
  return 0;
}

static void U32WriteAtSelector(BitWriter& bw, uint32_t value, const U32Dist ds[4],
                               int sel) {
  const U32Dist& d = ds[sel];
  bw.WriteBits(2, static_cast<uint64_t>(sel));
  switch (d.kind) {
    case U32Dist::kImm:
      break;
    case U32Dist::kBits:
      bw.WriteBits(static_cast<int>(d.n), value);
      break;
    case U32Dist::kBitsOffset:
      bw.WriteBits(static_cast<int>(d.n), value - d.p);
      break;
  }
}

static bool PackQuantizerParamsBundleByteAligned(
    uint32_t global_scale, uint32_t quant_dc, size_t old_len_bits,
    std::vector<uint8_t>* out_bytes, size_t* out_bit_len) {
  static const U32Dist kGlobalScaleDists[4] = {
      U32Dist::BitsOffset(11, 1), U32Dist::BitsOffset(11, 2049),
      U32Dist::BitsOffset(12, 4097), U32Dist::BitsOffset(16, 8193)};
  static const U32Dist kQuantDcDists[4] = {
      U32Dist::Imm(16), U32Dist::BitsOffset(5, 1), U32Dist::BitsOffset(8, 1),
      U32Dist::BitsOffset(16, 1)};

  int best_sgs = -1;
  int best_sqc = -1;
  size_t best_bits = 0;
  int64_t best_abs_delta = -1;
  // Canonical (first-fit, what libjxl writes) selectors win whenever they keep
  // the byte alignment: then undoing an edit restores the original encoding.
  int canon_sgs = 0;
  while (canon_sgs < 3 &&
         !U32SelectorFits(global_scale, kGlobalScaleDists[canon_sgs])) {
    ++canon_sgs;
  }
  int canon_sqc = 0;
  while (canon_sqc < 3 && !U32SelectorFits(quant_dc, kQuantDcDists[canon_sqc])) {
    ++canon_sqc;
  }
  if (U32SelectorFits(global_scale, kGlobalScaleDists[canon_sgs]) &&
      U32SelectorFits(quant_dc, kQuantDcDists[canon_sqc])) {
    const size_t bits = U32SelectorTotalBits(kGlobalScaleDists[canon_sgs]) +
                        U32SelectorTotalBits(kQuantDcDists[canon_sqc]);
    if ((static_cast<int64_t>(bits) - static_cast<int64_t>(old_len_bits)) % 8 ==
        0) {
      best_sgs = canon_sgs;
      best_sqc = canon_sqc;
    }
  }
  for (int sgs = 0; best_sgs < 0 && sgs < 4; ++sgs) {
    if (!U32SelectorFits(global_scale, kGlobalScaleDists[sgs])) continue;
    const size_t gs_bits = U32SelectorTotalBits(kGlobalScaleDists[sgs]);
    for (int sqc = 0; sqc < 4; ++sqc) {
      if (!U32SelectorFits(quant_dc, kQuantDcDists[sqc])) continue;
      const size_t bits = gs_bits + U32SelectorTotalBits(kQuantDcDists[sqc]);
      const int64_t bit_delta =
          static_cast<int64_t>(bits) - static_cast<int64_t>(old_len_bits);
      if (bit_delta % 8 != 0) continue;
      const int64_t ad = bit_delta >= 0 ? bit_delta : -bit_delta;
      const bool better =
          best_sgs < 0 || ad < best_abs_delta ||
          (ad == best_abs_delta && bits < best_bits);
      if (better) {
        best_sgs = sgs;
        best_sqc = sqc;
        best_bits = bits;
        best_abs_delta = ad;
      }
    }
  }
  if (best_sgs < 0) {
    return false;
  }

  BitWriter bw;
  U32WriteAtSelector(bw, global_scale, kGlobalScaleDists, best_sgs);
  U32WriteAtSelector(bw, quant_dc, kQuantDcDists, best_sqc);
  *out_bit_len = bw.bit_pos();
  *out_bytes = bw.TakeBytes();
  return true;
}

// Prefer byte-aligned bundle (no tail padding); otherwise canonical WriteU32
// first-fit encoding plus |tail_pad_bits| zero bits after chunk0 tail.
static void PackQuantizerParamsBundle(uint32_t global_scale, uint32_t quant_dc,
                                      size_t old_len_bits,
                                      std::vector<uint8_t>* out_bytes,
                                      size_t* out_bit_len, size_t* tail_pad_bits) {
  if (PackQuantizerParamsBundleByteAligned(global_scale, quant_dc, old_len_bits,
                                           out_bytes, out_bit_len)) {
    *tail_pad_bits = 0;
    return;
  }
  BitWriter bw;
  WriteU32(bw, global_scale, U32Dist::BitsOffset(11, 1),
           U32Dist::BitsOffset(11, 2049), U32Dist::BitsOffset(12, 4097),
           U32Dist::BitsOffset(16, 8193));
  WriteU32(bw, quant_dc, U32Dist::Imm(16), U32Dist::BitsOffset(5, 1),
           U32Dist::BitsOffset(8, 1), U32Dist::BitsOffset(16, 1));
  *out_bit_len = bw.bit_pos();
  *out_bytes = bw.TakeBytes();
  const int64_t d =
      static_cast<int64_t>(*out_bit_len) - static_cast<int64_t>(old_len_bits);
  int64_t r = d % 8;
  if (r < 0) r += 8;
  *tail_pad_bits = static_cast<size_t>((8 - r) % 8);
}

static bool PhysicalStreamIndexForLogical0Ops(const FramedUnit& fu,
                                              size_t* p0) {
  if (fu.toc_decoded_sizes.empty()) return false;
  if (fu.toc_perm.empty()) {
    *p0 = 0;
    return true;
  }
  for (size_t p = 0; p < fu.toc_perm.size(); ++p) {
    if (fu.toc_perm[p] == 0) {
      *p0 = p;
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// LF-global quantizer region: QuantizerParams, then (VarDCT) the block context
// map and LfChannelCorrelation. Edits to global_scale and to the channel
// correlation share one splice so their bit-length changes are padded (or
// unpadded) once.

static const U32Dist kGsDists[4] = {
    U32Dist::BitsOffset(11, 1), U32Dist::BitsOffset(11, 2049),
    U32Dist::BitsOffset(12, 4097), U32Dist::BitsOffset(16, 8193)};
static const U32Dist kQdcDists[4] = {
    U32Dist::Imm(16), U32Dist::BitsOffset(5, 1), U32Dist::BitsOffset(8, 1),
    U32Dist::BitsOffset(16, 1)};

static int U32CanonicalSelector(uint32_t value, const U32Dist ds[4]) {
  for (int sel = 0; sel < 4; ++sel) {
    if (U32SelectorFits(value, ds[sel])) return sel;
  }
  return -1;
}

struct RegionBits {
  std::vector<uint8_t> bytes;
  size_t len = 0;
};

// Candidate encodings of the QuantizerParams bundle, canonical first. While
// the values are unchanged only the verbatim original bits are offered: an
// undo that does not mention them must find them as they were.
static void QuantizerEncodings(const FramedUnit& fu,
                               std::vector<RegionBits>* out) {
  out->clear();
  const uint32_t gs = fu.lf_global_quantizer_global_scale;
  const uint32_t qdc = fu.lf_global_quantizer_quant_dc;
  if (gs == fu.lf_global_quantizer_orig_global_scale &&
      qdc == fu.lf_global_quantizer_orig_quant_dc) {
    out->push_back({fu.lf_global_quantizer_orig_bits,
                    fu.lf_global_quantizer_rel_region_old_len_bits});
    return;
  }
  const int cg = U32CanonicalSelector(gs, kGsDists);
  const int cq = U32CanonicalSelector(qdc, kQdcDists);
  const auto add = [&](int sg, int sq) {
    BitWriter bw;
    U32WriteAtSelector(bw, gs, kGsDists, sg);
    U32WriteAtSelector(bw, qdc, kQdcDists, sq);
    RegionBits rb;
    rb.len = bw.bit_pos();
    rb.bytes = bw.TakeBytes();
    out->push_back(std::move(rb));
  };
  add(cg, cq);
  for (int sg = 0; sg < 4; ++sg) {
    if (!U32SelectorFits(gs, kGsDists[sg])) continue;
    for (int sq = 0; sq < 4; ++sq) {
      if (!U32SelectorFits(qdc, kQdcDists[sq])) continue;
      if (sg == cg && sq == cq) continue;
      add(sg, sq);
    }
  }
}

static void ChanCorrEncodings(const LfChanCorr& cc,
                              std::vector<RegionBits>* out) {
  out->clear();
  const auto add = [&](int sel) {
    BitWriter bw;
    WriteLfChanCorr(bw, cc, sel);
    RegionBits rb;
    rb.len = bw.bit_pos();
    rb.bytes = bw.TakeBytes();
    out->push_back(std::move(rb));
  };
  if (cc.all_default || cc.colour_factor_selector >= 0) {
    add(cc.colour_factor_selector);
    return;
  }
  const int canon = U32CanonicalSelector(cc.colour_factor, kColourFactorDists);
  add(canon);
  for (int sel = 0; sel < 4; ++sel) {
    if (sel != canon && U32SelectorFits(cc.colour_factor, kColourFactorDists[sel])) {
      add(sel);
    }
  }
}

// Rebuilds the quantizer-region splice of |fu| from its current global_scale /
// quant_dc and LfChannelCorrelation (reverting an earlier repack of the frame
// first). Canonical encodings are used when the size change is whole bytes;
// otherwise another U32 selector of an edited field, else zero bits appended
// to the LF-global chunk0 tail. |unpad| > 0 instead removes that many zero
// tail bits (exact undo of an edit that padded).
static bool RepackLfGlobalQuantRegion(FramedUnit& fu, size_t fi, size_t unpad,
                                      const char* opt) {
  size_t p0 = 0;
  if (!PhysicalStreamIndexForLogical0Ops(fu, &p0) ||
      p0 >= fu.toc_decoded_sizes.size()) {
    fprintf(stderr, "jxltran: %s: invalid TOC (frame %" PRIuS ")\n", opt, fi);
    return false;
  }
  if (fu.lf_global_quantizer_edit) {
    const int64_t prev = fu.lf_global_quantizer_delta_bytes;
    fu.toc_decoded_sizes[p0] = static_cast<uint32_t>(
        static_cast<int64_t>(fu.toc_decoded_sizes[p0]) - prev);
    fu.body_bit_length = static_cast<size_t>(
        static_cast<int64_t>(fu.body_bit_length) - prev * 8);
  }
  fu.lf_global_quantizer_edit = false;
  fu.lf_global_quantizer_delta_bytes = 0;
  fu.lf_global_quantizer_toc_reencode = false;
  fu.lf_global_quantizer_new_region_bits.clear();
  fu.lf_global_quantizer_new_region_len_bits = 0;
  fu.lf_global_quantizer_tail_pad_bits = 0;
  fu.lf_global_quantizer_tail_trim_bits = 0;
  fu.lf_global_quantizer_splice_old_len_bits =
      fu.lf_global_quantizer_rel_region_old_len_bits;

  const bool q_changed =
      fu.lf_global_quantizer_global_scale !=
          fu.lf_global_quantizer_orig_global_scale ||
      fu.lf_global_quantizer_quant_dc != fu.lf_global_quantizer_orig_quant_dc;
  const bool cc_changed =
      fu.lf_global_chan_corr_parsed &&
      fu.lf_global_chan_corr != fu.lf_global_chan_corr_orig;
  if (!q_changed && !cc_changed) {
    if (unpad != 0) {
      fprintf(stderr,
              "jxltran: %s: frame %" PRIuS
              " has no LF-global quantizer edit to realign\n",
              opt, fi);
      return false;
    }
    return true;
  }
  if (fu.lf_global_quantizer_rel_region_old_len_bits == 0) {
    fprintf(stderr,
            "jxltran: %s: zero-length quantizer bundle in frame %" PRIuS "\n",
            opt, fi);
    return false;
  }

  size_t old_len = fu.lf_global_quantizer_rel_region_old_len_bits;
  if (cc_changed) {
    old_len += fu.lf_global_block_ctx_len_bits +
               fu.lf_global_chan_corr_old_len_bits;
  }
  std::vector<RegionBits> qe;
  std::vector<RegionBits> ce;
  QuantizerEncodings(fu, &qe);
  if (cc_changed) {
    ChanCorrEncodings(fu.lf_global_chan_corr, &ce);
  } else {
    ce.push_back(RegionBits());
  }
  const size_t mid_len = cc_changed ? fu.lf_global_block_ctx_len_bits : 0;
  const auto misalign = [&](size_t qi, size_t ci) -> int64_t {
    return static_cast<int64_t>(qe[qi].len + mid_len + ce[ci].len) -
           static_cast<int64_t>(old_len) - static_cast<int64_t>(unpad);
  };
  size_t bq = 0;
  size_t bc = 0;
  size_t pad = 0;
  if (misalign(0, 0) % 8 != 0) {
    if (unpad != 0) {
      fprintf(stderr,
              "jxltran: %s: %u bits do not realign the LF-global quantizer "
              "region (frame %" PRIuS ")\n",
              opt, static_cast<unsigned>(unpad), fi);
      return false;
    }
    bool found = false;
    int64_t best_ad = 0;
    size_t best_bits = 0;
    for (size_t qi = 0; qi < qe.size(); ++qi) {
      for (size_t ci = 0; ci < ce.size(); ++ci) {
        const int64_t d = misalign(qi, ci);
        if (d % 8 != 0) continue;
        const int64_t ad = d < 0 ? -d : d;
        const size_t bits = qe[qi].len + ce[ci].len;
        if (!found || ad < best_ad || (ad == best_ad && bits < best_bits)) {
          found = true;
          best_ad = ad;
          best_bits = bits;
          bq = qi;
          bc = ci;
        }
      }
    }
    if (!found) {
      int64_t r = misalign(0, 0) % 8;
      if (r < 0) r += 8;
      pad = static_cast<size_t>((8 - r) % 8);
    }
  }

  BitWriter bw;
  bw.AppendBitsRange(qe[bq].bytes.data(), 0, qe[bq].len);
  if (cc_changed) {
    bw.AppendBitsRange(fu.lf_global_block_ctx_bits.data(), 0, mid_len);
    bw.AppendBitsRange(ce[bc].bytes.data(), 0, ce[bc].len);
  }
  const size_t nbits = bw.bit_pos();
  const int64_t bit_delta = static_cast<int64_t>(nbits) -
                            static_cast<int64_t>(old_len) +
                            static_cast<int64_t>(pad) -
                            static_cast<int64_t>(unpad);
  const int64_t delta_bytes = bit_delta / 8;
  if (bit_delta != delta_bytes * 8) {
    fprintf(stderr, "jxltran: %s: internal bit delta error (frame %" PRIuS ")\n",
            opt, fi);
    return false;
  }
  const int64_t new_sz =
      static_cast<int64_t>(fu.toc_decoded_sizes[p0]) + delta_bytes;
  const int64_t new_body = static_cast<int64_t>(fu.body_bit_length) + bit_delta;
  if (new_sz < 0 || new_sz > static_cast<int64_t>(UINT32_MAX) || new_body < 0) {
    fprintf(stderr,
            "jxltran: %s: TOC section 0 size overflow (frame %" PRIuS ")\n",
            opt, fi);
    return false;
  }
  fu.toc_decoded_sizes[p0] = static_cast<uint32_t>(new_sz);
  fu.body_bit_length = static_cast<size_t>(new_body);
  fu.lf_global_quantizer_edit = true;
  fu.lf_global_quantizer_delta_bytes = static_cast<int32_t>(delta_bytes);
  fu.lf_global_quantizer_toc_reencode = (delta_bytes != 0);
  fu.lf_global_quantizer_new_region_bits = bw.TakeBytes();
  fu.lf_global_quantizer_new_region_len_bits = nbits;
  fu.lf_global_quantizer_tail_pad_bits = static_cast<uint8_t>(pad);
  fu.lf_global_quantizer_tail_trim_bits = static_cast<uint8_t>(unpad);
  fu.lf_global_quantizer_splice_old_len_bits = old_len;
  return true;
}

// Common refusals for edits of the LF-global quantizer region.
static bool QuantRegionEditable(const FramedUnit& fu, size_t fi,
                                const char* opt) {
  if (fu.spline_edit) {
    fprintf(stderr,
            "jxltran: %s: cannot combine with spline edits on frame %" PRIuS
            "\n",
            opt, fi);
    return false;
  }
  if (fu.toc_strip_perm_reorder || !fu.toc_body_stream_shuffle.empty()) {
    fprintf(stderr,
            "jxltran: %s: cannot combine with TOC strip / center-first shuffle "
            "on frame %" PRIuS "\n",
            opt, fi);
    return false;
  }
  return true;
}

bool ApplyLfGlobalScale(ParsedCodestream* cs, bool change,
                        uint32_t global_scale,
                        const std::vector<size_t>* only_frames) {
  if (!change) return true;
  static const char kOpt[] = "--lf-global-scale";

  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };

  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    FramedUnit& fu = cs->frames[fi];
    const FrameHeader& fh = fu.frame;
    const uint32_t ft = fh.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) continue;
    if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) continue;
    if (fh.encoding == kFrameEncModular) continue;

    if (!fu.lf_global_quantizer_parsed) {
      fprintf(stderr,
              "jxltran: --lf-global-scale: VarDCT quantizer bundle not available "
              "in frame %" PRIuS " (LF-global prefix parse failed, modular frame, "
              "or unsupported layout)\n",
              fi);
      return false;
    }
    if (!QuantRegionEditable(fu, fi, kOpt)) return false;
    if (global_scale == fu.lf_global_quantizer_global_scale) {
      continue;
    }
    if (global_scale < 1u || global_scale > 73728u) {
      fprintf(stderr,
              "jxltran: --lf-global-scale: value %u out of range (use "
              "1..73728, frame %" PRIuS ")\n",
              static_cast<unsigned>(global_scale), fi);
      return false;
    }
    fu.lf_global_quantizer_global_scale = global_scale;
    if (!RepackLfGlobalQuantRegion(fu, fi, 0, kOpt)) return false;
  }

  return true;
}

bool ApplyLfGlobalUnpad(ParsedCodestream* cs,
                        const std::vector<std::pair<size_t, uint8_t>>& pairs) {
  static const char kOpt[] = "--lf-global-unpad";
  for (const auto& pr : pairs) {
    if (pr.first >= cs->frames.size()) {
      fprintf(stderr, "jxltran: %s: frame %" PRIuS " out of range\n", kOpt,
              pr.first);
      return false;
    }
    FramedUnit& fu = cs->frames[pr.first];
    if (!fu.lf_global_quantizer_edit) {
      fprintf(stderr,
              "jxltran: %s: frame %" PRIuS
              " has no LF-global quantizer edit to realign\n",
              kOpt, pr.first);
      return false;
    }
    if (!RepackLfGlobalQuantRegion(fu, pr.first, pr.second, kOpt)) {
      return false;
    }
  }
  return true;
}

// Applies per-frame |changes| (frame_index npos = every eligible frame in
// |only_frames| not named explicitly). |eligible| returns 1 (apply), 0 (skip
// silently; only for implicit frames) or -1 (error, message printed).
template <typename Change>
static bool ApplyPerFrameChanges(
    ParsedCodestream* cs, const std::vector<Change>& changes,
    const std::vector<size_t>* only_frames, const char* opt,
    const std::function<int(size_t, bool)>& eligible,
    const std::function<bool(size_t, const Change&)>& apply) {
  std::vector<bool> done(cs->frames.size(), false);
  for (const Change& ch : changes) {
    if (ch.frame_index == static_cast<size_t>(-1)) continue;
    if (ch.frame_index >= cs->frames.size()) {
      fprintf(stderr, "jxltran: %s: frame %" PRIuS " out of range\n", opt,
              ch.frame_index);
      return false;
    }
    if (done[ch.frame_index]) {
      fprintf(stderr, "jxltran: %s: frame %" PRIuS " given twice\n", opt,
              ch.frame_index);
      return false;
    }
    if (eligible(ch.frame_index, true) != 1) return false;
    if (!apply(ch.frame_index, ch)) return false;
    done[ch.frame_index] = true;
  }
  for (const Change& ch : changes) {
    if (ch.frame_index != static_cast<size_t>(-1)) continue;
    for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
      if (done[fi]) continue;
      if (only_frames != nullptr && !only_frames->empty() &&
          !std::binary_search(only_frames->begin(), only_frames->end(), fi)) {
        continue;
      }
      const int e = eligible(fi, false);
      if (e < 0) return false;
      if (e == 0) continue;
      if (!apply(fi, ch)) return false;
      done[fi] = true;
    }
  }
  return true;
}

static bool IsRegularOrSkipProgressive(const FramedUnit& fu) {
  return fu.frame.frame_type == kFrameTypeRegular ||
         fu.frame.frame_type == kFrameTypeSkipProgressive;
}

std::string QmScaleSpecOf(const FrameHeader& fh) {
  char buf[16];
  snprintf(buf, sizeof(buf), "%u/%u", static_cast<unsigned>(fh.x_qm_scale),
           static_cast<unsigned>(fh.b_qm_scale));
  return buf;
}

bool ParseQmScaleSpec(const char* s, uint32_t* x, uint32_t* b) {
  if (strlen(s) != 3 || s[1] != '/' || s[0] < '0' || s[0] > '7' ||
      s[2] < '0' || s[2] > '7') {
    return false;
  }
  *x = static_cast<uint32_t>(s[0] - '0');
  *b = static_cast<uint32_t>(s[2] - '0');
  return true;
}

bool ApplySetQmScale(ParsedCodestream* cs,
                     const std::vector<QmScaleChange>& changes,
                     const std::vector<size_t>* only_frames) {
  static const char kOpt[] = "--set-qm-scale";
  const bool xyb = cs->image.metadata.xyb_encoded;
  const auto eligible = [&](size_t fi, bool explicit_frame) -> int {
    const FramedUnit& fu = cs->frames[fi];
    if (xyb && fu.frame.encoding == kFrameEncVarDCT &&
        IsRegularOrSkipProgressive(fu)) {
      return 1;
    }
    if (explicit_frame) {
      fprintf(stderr,
              "jxltran: %s: frame %" PRIuS
              " is not a regular XYB VarDCT frame (no x_qm_scale / "
              "b_qm_scale)\n",
              kOpt, fi);
      return -1;
    }
    return 0;
  };
  const auto apply = [&](size_t fi, const QmScaleChange& ch) -> bool {
    cs->frames[fi].frame.x_qm_scale = ch.x;
    cs->frames[fi].frame.b_qm_scale = ch.b;
    return true;
  };
  return ApplyPerFrameChanges<QmScaleChange>(cs, changes, only_frames, kOpt,
                                             eligible, apply);
}

std::string LfChanCorrSpecOf(const LfChanCorr& cc) {
  if (cc.all_default) return "default";
  char buf[64];
  snprintf(buf, sizeof(buf), "%u/%04x/%04x/%u/%u",
           static_cast<unsigned>(cc.colour_factor),
           static_cast<unsigned>(cc.base_x_f16),
           static_cast<unsigned>(cc.base_b_f16),
           static_cast<unsigned>(cc.x_factor_lf),
           static_cast<unsigned>(cc.b_factor_lf));
  std::string out = buf;
  if (cc.colour_factor_selector >= 0) {
    snprintf(buf, sizeof(buf), "/s%d", cc.colour_factor_selector);
    out += buf;
  }
  return out;
}

bool ParseLfChanCorrSpec(const char* s, LfChanCorr* out) {
  *out = LfChanCorr();
  if (strcmp(s, "default") == 0) return true;
  unsigned cf = 0;
  unsigned bx = 0;
  unsigned bb = 0;
  unsigned xlf = 0;
  unsigned blf = 0;
  int sel = -1;
  int consumed = 0;
  if (sscanf(s, "%u/%4x/%4x/%u/%u%n", &cf, &bx, &bb, &xlf, &blf, &consumed) !=
      5) {
    return false;
  }
  const char* rest = s + consumed;
  if (*rest != '\0') {
    int c2 = 0;
    if (sscanf(rest, "/s%d%n", &sel, &c2) != 1 || rest[c2] != '\0' ||
        sel < 0 || sel > 3) {
      return false;
    }
  }
  if (xlf > 255 || blf > 255 || cf == 0) return false;
  LfChanCorr cc;
  cc.all_default = false;
  cc.colour_factor = cf;
  cc.base_x_f16 = static_cast<uint16_t>(bx);
  cc.base_b_f16 = static_cast<uint16_t>(bb);
  cc.x_factor_lf = static_cast<uint8_t>(xlf);
  cc.b_factor_lf = static_cast<uint8_t>(blf);
  cc.colour_factor_selector = sel;
  if (sel >= 0 ? !U32SelectorFits(cf, kColourFactorDists[sel])
               : U32CanonicalSelector(cf, kColourFactorDists) < 0) {
    return false;
  }
  if (sel >= 0 && sel == U32CanonicalSelector(cf, kColourFactorDists)) {
    cc.colour_factor_selector = -1;
  }
  if (!std::isfinite(F16BitsToFloat(cc.base_x_f16)) ||
      !std::isfinite(F16BitsToFloat(cc.base_b_f16)) ||
      std::fabs(F16BitsToFloat(cc.base_x_f16)) > 4.f ||
      std::fabs(F16BitsToFloat(cc.base_b_f16)) > 4.f) {
    return false;
  }
  *out = cc;
  return true;
}

static int LfChanCorrEligible(const ParsedCodestream& cs, size_t fi,
                              bool explicit_frame, const char* opt) {
  const FramedUnit& fu = cs.frames[fi];
  if (!IsRegularOrSkipProgressive(fu) ||
      fu.frame.encoding != kFrameEncVarDCT) {
    if (explicit_frame) {
      fprintf(stderr,
              "jxltran: %s: frame %" PRIuS
              " is not a regular / skip-progressive VarDCT frame\n",
              opt, fi);
      return -1;
    }
    return 0;
  }
  if (!fu.lf_global_chan_corr_parsed) {
    fprintf(stderr,
            "jxltran: %s: could not locate LfChannelCorrelation in frame "
            "%" PRIuS " (LF-global parse failed or unsupported layout)\n",
            opt, fi);
    return -1;
  }
  return QuantRegionEditable(fu, fi, opt) ? 1 : -1;
}

bool ApplySetLfChanCorr(ParsedCodestream* cs,
                        const std::vector<LfChanCorrChange>& changes,
                        const std::vector<size_t>* only_frames) {
  static const char kOpt[] = "--set-lf-chan-corr";
  const auto eligible = [&](size_t fi, bool explicit_frame) -> int {
    return LfChanCorrEligible(*cs, fi, explicit_frame, kOpt);
  };
  const auto apply = [&](size_t fi, const LfChanCorrChange& ch) -> bool {
    FramedUnit& fu = cs->frames[fi];
    if (fu.lf_global_chan_corr == ch.cc) return true;
    fu.lf_global_chan_corr = ch.cc;
    return RepackLfGlobalQuantRegion(fu, fi, 0, kOpt);
  };
  return ApplyPerFrameChanges<LfChanCorrChange>(cs, changes, only_frames, kOpt,
                                                eligible, apply);
}

// Number of ×0.8 qm_scale steps towards |s|, rounded towards zero so the HF
// never changes more than requested (0.8^k itself is hit exactly).
static int SaturationQmSteps(double s) {
  const double n = std::log(s) / std::log(0.8);
  return n >= 0 ? static_cast<int>(std::floor(n + 1e-6))
                : static_cast<int>(std::ceil(n - 1e-6));
}

// LfChannelCorrelation after scaling the chroma by |s_hf| (HF, via
// colour_factor and the base correlations) and by |s_lf| (LF, via
// x/b_factor_lf), rounded towards less change where a field is an integer.
static LfChanCorr ScaleLfChanCorr(const LfChanCorr& in, double s_hf,
                                  double s_lf) {
  const LfChanCorr d;  // defaults
  const LfChanCorr& o = in.all_default ? d : in;
  const double cf = o.colour_factor;
  const double bx = F16BitsToFloat(o.base_x_f16);
  const double bb = F16BitsToFloat(o.base_b_f16);
  const double t = cf / s_hf;
  double cfn = s_hf < 1 ? std::floor(t + 1e-9) : std::ceil(t - 1e-9);
  cfn = std::min(65793.0, std::max(2.0, cfn));
  LfChanCorr n;
  n.all_default = false;
  n.colour_factor = static_cast<uint32_t>(cfn);
  n.base_x_f16 = FloatToF16Bits(static_cast<float>(s_hf * bx));
  n.base_b_f16 = FloatToF16Bits(static_cast<float>(1.0 + s_hf * (bb - 1.0)));
  const double bxn = F16BitsToFloat(n.base_x_f16);
  const double bbn = F16BitsToFloat(n.base_b_f16);
  // LF: YtoX = base_x + (x_factor_lf - 128) / colour_factor should become
  // s_lf times the original (for B: YtoB - 1).
  const double kx = s_lf * (bx + (o.x_factor_lf - 128.0) / cf);
  const double kb = s_lf * (bb - 1.0 + (o.b_factor_lf - 128.0) / cf);
  const double xlf = 128.0 + std::round((kx - bxn) * cfn);
  const double blf = 128.0 + std::round((kb + 1.0 - bbn) * cfn);
  n.x_factor_lf = static_cast<uint8_t>(std::min(255.0, std::max(0.0, xlf)));
  n.b_factor_lf = static_cast<uint8_t>(std::min(255.0, std::max(0.0, blf)));
  if (n.colour_factor == d.colour_factor && n.base_x_f16 == d.base_x_f16 &&
      n.base_b_f16 == d.base_b_f16 && n.x_factor_lf == d.x_factor_lf &&
      n.b_factor_lf == d.b_factor_lf) {
    return d;
  }
  return n;
}

bool ApplySaturation(ParsedCodestream* cs, float s,
                     const std::vector<size_t>* only_frames,
                     SaturationReport* report) {
  static const char kOpt[] = "--saturation";
  *report = SaturationReport();
  if (!std::isfinite(s) || s <= 0.f) {
    fprintf(stderr,
            "jxltran: %s: the dequantization method needs a positive finite "
            "factor (S = 0, greyscale, needs the opsin method: XYB images)\n",
            kOpt);
    return false;
  }
  if (std::fabs(s - 1.f) <= 1e-6f) return true;
  const bool xyb = cs->image.metadata.xyb_encoded;
  const int d = SaturationQmSteps(s);
  for (size_t fi = 0; fi < cs->frames.size(); ++fi) {
    if (only_frames != nullptr && !only_frames->empty() &&
        !std::binary_search(only_frames->begin(), only_frames->end(), fi)) {
      continue;
    }
    FramedUnit& fu = cs->frames[fi];
    if (!IsRegularOrSkipProgressive(fu)) continue;
    if (fu.frame.encoding == kFrameEncModular) {
      report->modular_skipped.push_back(fi);
      continue;
    }
    // With an LF frame (progressive DC) the LF image comes from that Modular
    // frame and this frame's LF dequantization is unused.
    const bool uses_lf_frame = (fu.frame.flags & kFrameFlagUseLfFrame) != 0;
    char lf_desc[64];
    if (uses_lf_frame) {
      report->lf_frame_users.push_back(fi);
      snprintf(lf_desc, sizeof(lf_desc), "LF unchanged (LF frame)");
    } else {
      const float m[3] = {s, 1.f, s};
      const std::vector<size_t> one{fi};
      if (!ApplyLfDcQuantMul(cs, true, m, &one)) return false;
      report->lf_frames.push_back(fi);
      snprintf(lf_desc, sizeof(lf_desc), "LF ×%.3g", static_cast<double>(s));
    }
    char line[256];
    if (!xyb) {
      report->ycbcr_frames.push_back(fi);
      snprintf(line, sizeof(line), "frame %" PRIuS ": %s (Cb, Cr) only", fi,
               lf_desc);
      report->lines.push_back(line);
      continue;
    }
    FrameHeader& fh = fu.frame;
    const int x_new = std::min(7, std::max(0, static_cast<int>(fh.x_qm_scale) + d));
    const int b_new = std::min(7, std::max(0, static_cast<int>(fh.b_qm_scale) + d));
    const int dx = x_new - static_cast<int>(fh.x_qm_scale);
    const int db = b_new - static_cast<int>(fh.b_qm_scale);
    const double shx = std::pow(0.8, dx);
    const double shb = std::pow(0.8, db);
    // colour_factor is shared: if a clamp made X and B differ, use the step
    // closest to 1 (less change).
    const int dcf = std::abs(dx) <= std::abs(db) ? dx : db;
    const double scf = std::pow(0.8, dcf);
    fh.x_qm_scale = static_cast<uint32_t>(x_new);
    fh.b_qm_scale = static_cast<uint32_t>(b_new);
    std::string cfl;
    if (dcf != 0) {
      if (LfChanCorrEligible(*cs, fi, true, kOpt) != 1) return false;
      const LfChanCorr before = fu.lf_global_chan_corr;
      const LfChanCorr after =
          ScaleLfChanCorr(before, scf, uses_lf_frame ? 1.0 : s);
      if (after != before) {
        fu.lf_global_chan_corr = after;
        if (!RepackLfGlobalQuantRegion(fu, fi, 0, kOpt)) return false;
      }
      char b2[96];
      snprintf(b2, sizeof(b2), ", CfL colour_factor %u -> %u",
               static_cast<unsigned>(before.all_default ? 84
                                                        : before.colour_factor),
               static_cast<unsigned>(after.all_default ? 84
                                                       : after.colour_factor));
      cfl = b2;
    }
    if (dx == db) {
      snprintf(line, sizeof(line), "frame %" PRIuS ": %s, HF ×%.3g%s", fi,
               lf_desc, shx, cfl.c_str());
    } else {
      snprintf(line, sizeof(line), "frame %" PRIuS ": %s, HF ×%.3g (X) ×%.3g (B)%s",
               fi, lf_desc, shx, shb, cfl.c_str());
    }
    report->lines.push_back(line);
  }
  return true;
}

static bool ReadPathToString(const char* path, std::string* out) {
  FILE* f = fopen(path, "rb");
  if (f == nullptr) {
    fprintf(stderr, "jxltran: could not open '%s'\n", path);
    return false;
  }
  if (fseek(f, 0, SEEK_END) != 0) {
    fclose(f);
    return false;
  }
  const long sz = ftell(f);
  if (sz < 0) {
    fclose(f);
    return false;
  }
  if (fseek(f, 0, SEEK_SET) != 0) {
    fclose(f);
    return false;
  }
  out->assign(static_cast<size_t>(sz), '\0');
  if (sz > 0 &&
      fread(out->data(), 1, static_cast<size_t>(sz), f) !=
          static_cast<size_t>(sz)) {
    fclose(f);
    return false;
  }
  fclose(f);
  return true;
}

// Replaces the LF-global spline entropy span of |fu| (empty when the frame has
// no splines) with |new_bits| bits of |new_mid| and schedules the splice: body
// growth padded to whole bytes, TOC section 0 size updated.
static bool SpliceSplineEntropyBits(FramedUnit& fu, std::vector<uint8_t> new_mid,
                                    size_t new_bits, const char* opt) {
  const int64_t old_span_bits = static_cast<int64_t>(
      fu.lf_global_spline_region_abs_end_bit -
      fu.lf_global_spline_region_abs_start_bit);
  const int64_t new_span_bits = static_cast<int64_t>(new_bits);
  const int64_t delta_content = new_span_bits - old_span_bits;
  const int64_t old_body_bits =
      static_cast<int64_t>(fu.body_bit_length);
  const int64_t new_body_core = old_body_bits + delta_content;
  if (new_body_core < 0) {
    fprintf(stderr,
            "jxltran: %s: spline edit would make negative body length\n",
            opt);
    return false;
  }
  // Byte-align the whole frame body: pad with 0..7 zero bits. We do not parse
  // the entire LF-global bundle, so trailing bits in the last body byte may
  // already have been encoder padding—we cannot subtract those. Worst case we
  // add ~one redundant byte on top of what a full decoder would need.
  int64_t phase_mod = new_body_core % 8;
  if (phase_mod < 0) {
    phase_mod += 8;
  }
  const int64_t body_tail_pad = (8 - phase_mod) % 8;
  const int64_t delta_bits = delta_content + body_tail_pad;
  fu.spline_edit = true;
  fu.spline_edit_new_mid_bytes = std::move(new_mid);
  fu.spline_edit_new_mid_bits = new_bits;
  fu.spline_edit_delta_bits = delta_bits;
  fu.spline_edit_toc_reencode =
      !fu.toc_perm.empty() && fu.spline_edit_delta_bits != 0;

  fu.body_bit_length = static_cast<size_t>(
      static_cast<int64_t>(fu.body_bit_length) + delta_bits);
  if (!fu.toc_decoded_sizes.empty()) {
    size_t p0 = 0;
    if (fu.toc_perm.empty()) {
      p0 = 0;
    } else {
      bool found = false;
      for (size_t p = 0; p < fu.toc_perm.size(); ++p) {
        if (fu.toc_perm[p] == 0) {
          p0 = p;
          found = true;
          break;
        }
      }
      if (!found) {
        fprintf(stderr, "jxltran: %s: invalid TOC permutation\n", opt);
        return false;
      }
    }
    const int64_t dbytes = delta_bits / 8;
    const int64_t ns0 =
        static_cast<int64_t>(fu.toc_decoded_sizes[p0]) + dbytes;
    if (ns0 < 0 || ns0 > UINT32_MAX) {
      fprintf(stderr,
              "jxltran: %s: DC global section size invalid\n", opt);
      return false;
    }
    fu.toc_decoded_sizes[p0] = static_cast<uint32_t>(ns0);
    if (!EnsureSplineEditLfChunk0Budget(&fu)) {
      fprintf(stderr,
              "jxltran: %s: LF-global TOC budget does not match spline "
              "splice (internal)\n",
              opt);
      return false;
    }
  }
  return true;
}

bool ApplySplinesFromFile(ParsedCodestream* cs, const char* path,
                          const std::vector<size_t>* only_frames,
                          SplinesApplySummary* summary) {
  if (summary != nullptr) {
    summary->added_on_spline_free.clear();
    summary->replaced_existing_splines = false;
    summary->replaced_frames.clear();
  }
  std::string text;
  if (!ReadPathToString(path, &text)) {
    return false;
  }
  std::vector<std::pair<size_t, LfGlobalSplines>> blocks;
  if (!SplinesParseText(text, &blocks)) {
    fprintf(stderr, "jxltran: failed to parse splines text file '%s'\n", path);
    return false;
  }

  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };

  size_t applied = 0;
  for (const auto& blk : blocks) {
    const size_t fi = blk.first;
    if (!want_frame(fi)) {
      continue;
    }
    if (fi >= cs->frames.size()) {
      fprintf(stderr,
              "jxltran: --set-splines-from: frame %" PRIuS " is out of range\n",
              fi);
      return false;
    }
    FramedUnit& fu = cs->frames[fi];
    if (!IsRegularOrSkipProgressive(fu)) {
      fprintf(stderr,
              "jxltran: --set-splines-from: frame %" PRIuS " is not a regular or "
              "skip-progressive frame\n",
              fi);
      return false;
    }
    if (!fu.lf_global_spline_region_valid) {
      fprintf(stderr,
              "jxltran: --set-splines-from: spline entropy insert/replace span "
              "unknown for frame %" PRIuS " (LF-global prefix not parsed)\n",
              fi);
      return false;
    }
    const bool had_splines = (fu.frame.flags & kFrameFlagSplines) != 0;
    if (had_splines) {
      if (summary != nullptr) {
        summary->replaced_existing_splines = true;
        summary->replaced_frames.push_back(fi);
      }
      if (fu.lf_global_spline_region_abs_start_bit >=
          fu.lf_global_spline_region_abs_end_bit) {
        fprintf(stderr,
                "jxltran: --set-splines-from: frame %" PRIuS " has invalid spline "
                "entropy span\n",
                fi);
        return false;
      }
    } else {
      if (fu.lf_global_spline_region_abs_start_bit !=
          fu.lf_global_spline_region_abs_end_bit) {
        fprintf(stderr,
                "jxltran: --set-splines-from: frame %" PRIuS " spline insert point "
                "is inconsistent\n",
                fi);
        return false;
      }
      fu.frame.flags |= kFrameFlagSplines;
    }

    const uint32_t canvas_w = cs->image.size.width;
    const uint32_t canvas_h = cs->image.size.height;
    FrameTocMetrics m{};
    ComputeFrameTocMetrics(fu.frame, cs->image.metadata, canvas_w, canvas_h,
                          &m);
    const size_t num_pixels = m.xsize * m.ysize;
    LfGlobalSplines spl = blk.second;
    std::vector<uint8_t> enc;
    size_t enc_bits = 0;
    if (!EncodeSplinesBundleBits(spl, num_pixels, &enc, &enc_bits,
                                 /*pad_entropy_to_byte=*/false)) {
      fprintf(stderr,
              "jxltran: --set-splines-from: failed to re-encode splines for frame "
              "%" PRIuS " (hybrid-uint / entropy re-encoding failed)\n",
              fi);
      return false;
    }

    if (!SpliceSplineEntropyBits(fu, std::move(enc), enc_bits,
                                 "--set-splines-from")) {
      return false;
    }
    fu.lf_global_splines = std::move(spl);
    if (summary != nullptr && !had_splines) {
      summary->added_on_spline_free.emplace_back(fi, fu.spline_edit_delta_bits);
    }
    ++applied;
  }

  if (applied == 0) {
    fprintf(stderr,
            "jxltran: --set-splines-from: no spline bundles applied (empty "
            "file, parse error, or no matching frame indices)\n");
    return false;
  }
  return true;
}

bool ApplyRemoveSplinesAddOnly(ParsedCodestream* cs, size_t fi,
                               const int64_t* exact_forward_body_delta_bits) {
  if (fi >= cs->frames.size()) {
    fprintf(stderr,
            "jxltran: --clear-splines-frames: frame %" PRIuS " is out of range\n",
            fi);
    return false;
  }
  FramedUnit& fu = cs->frames[fi];
  if (!IsRegularOrSkipProgressive(fu)) {
    fprintf(stderr,
            "jxltran: --clear-splines-frames: frame %" PRIuS " is not a regular "
            "or skip-progressive frame\n",
            fi);
    return false;
  }
  if (!fu.lf_global_spline_region_valid) {
    fprintf(stderr,
            "jxltran: --clear-splines-frames: spline entropy span unknown for frame "
            "%" PRIuS " (LF-global prefix not parsed)\n",
            fi);
    return false;
  }
  if ((fu.frame.flags & kFrameFlagSplines) == 0) {
    fprintf(stderr,
            "jxltran: --clear-splines-frames: frame %" PRIuS " has no splines flag\n",
            fi);
    return false;
  }
  const int64_t old_span_bits = static_cast<int64_t>(
      fu.lf_global_spline_region_abs_end_bit -
      fu.lf_global_spline_region_abs_start_bit);
  if (old_span_bits <= 0) {
    fprintf(stderr,
            "jxltran: --clear-splines-frames: frame %" PRIuS " has no spline entropy "
            "to remove\n",
            fi);
    return false;
  }
  int64_t delta_bits;
  if (exact_forward_body_delta_bits != nullptr) {
    const int64_t D = *exact_forward_body_delta_bits;
    if (D <= 0 || (D % 8) != 0) {
      fprintf(stderr,
              "jxltran: internal spline undo: invalid forward body delta (%lld) "
              "for frame %" PRIuS "\n",
              static_cast<long long>(D), fi);
      return false;
    }
    if (static_cast<int64_t>(fu.body_bit_length) < D) {
      fprintf(stderr,
              "jxltran: internal spline undo: body shorter than forward delta "
              "(%" PRIuS ")\n",
              fi);
      return false;
    }
    delta_bits = -D;
  } else {
    const int64_t new_span_bits = 0;
    const int64_t delta_content = new_span_bits - old_span_bits;
    const int64_t old_body_bits = static_cast<int64_t>(fu.body_bit_length);
    const int64_t new_body_core = old_body_bits + delta_content;
    if (new_body_core < 0) {
      fprintf(stderr,
              "jxltran: --clear-splines-frames: frame %" PRIuS " edit would make "
              "negative body length\n",
              fi);
      return false;
    }
    int64_t phase_mod = new_body_core % 8;
    if (phase_mod < 0) {
      phase_mod += 8;
    }
    const int64_t body_tail_pad = (8 - phase_mod) % 8;
    delta_bits = delta_content + body_tail_pad;
  }
  fu.spline_edit = true;
  fu.spline_edit_new_mid_bytes.clear();
  fu.spline_edit_new_mid_bits = 0;
  fu.spline_edit_delta_bits = delta_bits;
  fu.spline_edit_toc_reencode =
      !fu.toc_perm.empty() && fu.spline_edit_delta_bits != 0;
  fu.frame.flags &= ~static_cast<uint64_t>(kFrameFlagSplines);
  fu.lf_global_splines.reset();
  // Keep lf_global_spline_*_{start,end}_bit as parsed from the source codestream
  // (the spline entropy span in LF-global). WriteCodestream splices that span
  // out using empty replacement bits; collapsing end to start would make the
  // splice a no-op and leave spline entropy in the output.

  fu.body_bit_length = static_cast<size_t>(
      static_cast<int64_t>(fu.body_bit_length) + delta_bits);
  if (!fu.toc_decoded_sizes.empty()) {
    size_t p0 = 0;
    if (fu.toc_perm.empty()) {
      p0 = 0;
    } else {
      bool found = false;
      for (size_t p = 0; p < fu.toc_perm.size(); ++p) {
        if (fu.toc_perm[p] == 0) {
          p0 = p;
          found = true;
          break;
        }
      }
      if (!found) {
        fprintf(stderr,
                "jxltran: --clear-splines-frames: invalid TOC permutation (frame "
                "%" PRIuS ")\n",
                fi);
        return false;
      }
    }
    const int64_t dbytes = delta_bits / 8;
    const int64_t ns0 =
        static_cast<int64_t>(fu.toc_decoded_sizes[p0]) + dbytes;
    if (ns0 < 0 || ns0 > UINT32_MAX) {
      fprintf(stderr,
              "jxltran: --clear-splines-frames: DC global section size invalid "
              "(frame %" PRIuS ")\n",
              fi);
      return false;
    }
    fu.toc_decoded_sizes[p0] = static_cast<uint32_t>(ns0);
    if (!EnsureSplineEditLfChunk0Budget(&fu)) {
      fprintf(stderr,
              "jxltran: spline undo: frame %" PRIuS " LF-global TOC budget does not "
              "match spline splice (internal)\n",
              fi);
      return false;
    }
  }
  return true;
}

bool ApplyClearSplinesOnFrames(ParsedCodestream* cs,
                               const std::vector<size_t>& frame_indices) {
  std::vector<size_t> uniq = frame_indices;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  for (size_t fi : uniq) {
    if (!ApplyRemoveSplinesAddOnly(cs, fi)) {
      return false;
    }
  }
  return true;
}

bool ApplySetSplineBits(ParsedCodestream* cs, size_t fi,
                        const std::vector<uint8_t>& bytes, size_t nbits) {
  if (nbits == 0) {
    return ApplyRemoveSplinesAddOnly(cs, fi);
  }
  if (fi >= cs->frames.size()) {
    fprintf(stderr,
            "jxltran: --set-spline-bits: frame %" PRIuS " is out of range\n", fi);
    return false;
  }
  FramedUnit& fu = cs->frames[fi];
  if (!IsRegularOrSkipProgressive(fu) || !fu.lf_global_spline_region_valid) {
    fprintf(stderr,
            "jxltran: --set-spline-bits: frame %" PRIuS " is not a regular frame "
            "with a parsed LF-global prefix\n",
            fi);
    return false;
  }
  if (bytes.size() != (nbits + 7) / 8) {
    fprintf(stderr, "jxltran: --set-spline-bits: bit count does not match data\n");
    return false;
  }
  const bool had_splines = (fu.frame.flags & kFrameFlagSplines) != 0;
  if (had_splines != (fu.lf_global_spline_region_abs_start_bit <
                      fu.lf_global_spline_region_abs_end_bit)) {
    fprintf(stderr,
            "jxltran: --set-spline-bits: frame %" PRIuS " has an inconsistent "
            "spline span\n",
            fi);
    return false;
  }
  if (!SpliceSplineEntropyBits(fu, bytes, nbits, "--set-spline-bits")) {
    return false;
  }
  fu.frame.flags |= kFrameFlagSplines;
  fu.lf_global_splines.reset();
  return true;
}

uint8_t ComputeLfGlobalChunk0TailPaddingTrimBytes(
    const uint8_t* long_cs, size_t long_sz, const ParsedCodestream& long_parsed,
    const uint8_t* ref_cs, size_t ref_sz, const ParsedCodestream& ref_parsed,
    size_t frame_index) {
  if (frame_index >= long_parsed.frames.size() ||
      frame_index >= ref_parsed.frames.size()) {
    return 0;
  }
  const FramedUnit& L = long_parsed.frames[frame_index];
  const FramedUnit& R = ref_parsed.frames[frame_index];
  if (L.toc_decoded_sizes.empty() || R.toc_decoded_sizes.empty()) {
    return 0;
  }
  std::vector<std::vector<uint8_t>> chunksL, chunksR;
  if (!ExtractFramedUnitBodyStreamChunks(long_cs, long_sz, L, &chunksL) ||
      !ExtractFramedUnitBodyStreamChunks(ref_cs, ref_sz, R, &chunksR)) {
    return 0;
  }
  size_t p0L = 0;
  size_t p0R = 0;
  if (!PhysicalStreamIndexForLogical0(L, &p0L) ||
      !PhysicalStreamIndexForLogical0(R, &p0R)) {
    return 0;
  }
  if (p0L >= chunksL.size() || p0R >= chunksR.size()) {
    return 0;
  }
  const std::vector<uint8_t>& cL = chunksL[p0L];
  const std::vector<uint8_t>& cR = chunksR[p0R];
  if (cL.size() < cR.size()) {
    return 0;
  }
  const size_t delta = cL.size() - cR.size();
  if (delta == 0 || delta > 255) {
    return 0;
  }
  if (memcmp(cL.data(), cR.data(), cR.size()) != 0) {
    return 0;
  }
  for (size_t i = cR.size(); i < cL.size(); ++i) {
    if (cL[i] != 0) {
      return 0;
    }
  }
  return static_cast<uint8_t>(delta);
}

bool ApplyLfGlobalPhysicalChunk0TailTrim(ParsedCodestream* cs, size_t fi,
                                         uint8_t trim_bytes) {
  if (trim_bytes == 0) {
    return true;
  }
  if (trim_bytes > 255) {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes: trim count %u is out of "
            "range (max 255)\n",
            static_cast<unsigned>(trim_bytes));
    return false;
  }
  if (fi >= cs->frames.size()) {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes: frame %" PRIuS " is out "
            "of range\n",
            fi);
    return false;
  }
  FramedUnit& fu = cs->frames[fi];
  const bool spline_clear_tail = fu.spline_edit;
  const bool quantizer_scale_tail = fu.lf_global_quantizer_edit;
  if (!spline_clear_tail && !quantizer_scale_tail) {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes: frame %" PRIuS " must "
            "follow --clear-splines-frames, --set-spline-bits or --lf-global-scale on "
            "the same pass\n",
            fi);
    return false;
  }
  if (fu.toc_decoded_sizes.empty()) {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes: frame %" PRIuS " has no "
            "TOC sizes\n",
            fi);
    return false;
  }
  size_t p0 = 0;
  if (!PhysicalStreamIndexForLogical0(fu, &p0)) {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes: frame %" PRIuS " has "
            "invalid TOC permutation\n",
            fi);
    return false;
  }
  if (fu.toc_decoded_sizes[p0] < trim_bytes) {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes: frame %" PRIuS " section "
            "0 too small to trim\n",
            fi);
    return false;
  }
  const int64_t bits = static_cast<int64_t>(trim_bytes) * 8;
  if (static_cast<int64_t>(fu.body_bit_length) < bits) {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes: frame %" PRIuS " body "
            "too small\n",
            fi);
    return false;
  }
  fu.toc_decoded_sizes[p0] =
      static_cast<uint32_t>(static_cast<int64_t>(fu.toc_decoded_sizes[p0]) -
                            static_cast<int64_t>(trim_bytes));
  fu.body_bit_length =
      static_cast<size_t>(static_cast<int64_t>(fu.body_bit_length) - bits);
  if (spline_clear_tail) {
    // No EnsureSplineEditLfChunk0Budget here: the trimmed bytes are the
    // padding a spline insert appended after the old section tail, which the
    // budget counts as payload. The writer drops them only if they are zero.
    fu.spline_edit_delta_bits -= bits;
  } else {
    fu.lf_global_quantizer_delta_bytes -= static_cast<int32_t>(trim_bytes);
    if (fu.lf_global_quantizer_delta_bytes < 0) {
      fprintf(stderr,
              "jxltran: --lf-global-chunk0-tail-trim-bytes: frame %" PRIuS " trim "
              "exceeds LF-global quantizer size delta\n",
              fi);
      return false;
    }
  }
  return true;
}

bool ApplyFrameBlendExactRestore(ParsedCodestream* cs, size_t frame_index,
                                 const FrameBlendingInfo& main,
                                 const std::vector<FrameBlendingInfo>& ec,
                                 uint32_t save_as_reference) {
  if (frame_index >= cs->frames.size()) {
    return false;
  }
  FrameHeader& fh = cs->frames[frame_index].frame;
  if (fh.frame_type != kFrameTypeRegular &&
      fh.frame_type != kFrameTypeSkipProgressive) {
    return false;
  }
  fh.blending_info = main;
  fh.ec_blending_info = ec;
  fh.save_as_reference = save_as_reference;
  return true;
}

void GabEffectiveWeights6(bool modular_encoding, bool restoration_all_default,
                          const ParsedRestorationFilter& rf, float out6[6]) {
  ParsedRestorationFilter eff = rf;
  if (restoration_all_default) {
    eff = DefaultRestorationFilter(modular_encoding);
  }
  float w1[3];
  float w2[3];
  EffectiveGabWeights(eff, w1, w2);
  out6[0] = w1[0];
  out6[1] = w2[0];
  out6[2] = w1[1];
  out6[3] = w2[1];
  out6[4] = w1[2];
  out6[5] = w2[2];
}

namespace {

void NormalizeBlendingInfoForMode(uint32_t mode, uint32_t num_extra,
                                  bool is_partial_frame, FrameBlendingInfo* bi) {
  bi->mode = mode;
  const bool has_alpha = num_extra > 0 && (mode == 2u || mode == 3u);
  const bool has_clamp =
      num_extra > 0 && (mode == 2u || mode == 3u || mode == 4u);
  if (!has_alpha) bi->alpha_channel = 0;
  if (!has_clamp) bi->clamp = false;
  if (mode == 0u && !is_partial_frame) {
    bi->source = 0;
  } else {
    bi->source &= 3u;
  }
}

}  // namespace

bool ApplyFrameBlendOverrides(ParsedCodestream* cs,
                              const std::vector<FrameBlendOverride>& overrides) {
  const uint32_t cw = cs->image.size.width;
  const uint32_t ch = cs->image.size.height;
  const uint32_t nx = cs->image.metadata.num_extra;
  for (const FrameBlendOverride& o : overrides) {
    if (o.frame_index >= cs->frames.size()) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: frame index %" PRIuS " out of range "
              "(codestream has %" PRIuS " frames)\n",
              o.frame_index, cs->frames.size());
      return false;
    }
    if (o.mode > 4u) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: blend mode %u invalid "
              "(expect 0–4)\n",
              static_cast<unsigned>(o.mode));
      return false;
    }
    FrameHeader& fh = cs->frames[o.frame_index].frame;
    if (fh.frame_type != kFrameTypeRegular &&
        fh.frame_type != kFrameTypeSkipProgressive) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: frame %" PRIuS " is not "
              "regular/skip-progressive\n",
              o.frame_index);
      return false;
    }
    const bool partial = FrameNeedsBlendingSourceField(fh, cw, ch);

    NormalizeBlendingInfoForMode(o.mode, nx, partial, &fh.blending_info);
    if (fh.ec_blending_info.size() != nx) {
      fh.ec_blending_info.assign(nx, FrameBlendingInfo{});
    }
    for (size_t e = 0; e < nx; ++e) {
      NormalizeBlendingInfoForMode(o.mode, nx, partial, &fh.ec_blending_info[e]);
    }

    auto apply_one = [&](FrameBlendingInfo* bi) {
      if (o.set_alpha_channel) {
        bi->alpha_channel = o.alpha_channel;
      }
      if (o.set_clamp) {
        bi->clamp = o.clamp;
      }
      if (o.set_source) {
        bi->source = o.source;
      }
      return true;
    };

    if (!apply_one(&fh.blending_info)) return false;
    for (size_t e = 0; e < nx; ++e) {
      if (!apply_one(&fh.ec_blending_info[e])) return false;
    }

    if (o.set_save_as_reference) {
      if (fh.is_last) {
        fprintf(stderr,
                "jxltran: --set-frame-blends: target= applies only when the "
                "frame is not the last in the codestream (is_last is false)\n");
        return false;
      }
      if (o.save_as_reference > 3u) {
        fprintf(stderr,
                "jxltran: --set-frame-blends: target= must be in range 0–3\n");
        return false;
      }
      fh.save_as_reference = o.save_as_reference & 3u;
    }
  }
  return true;
}

bool RemapFrameBlendOverridesForKeepOrder(
    const std::vector<size_t>& frames_in_order, const size_t num_frames_before,
    std::vector<FrameBlendOverride>* overrides) {
  if (overrides == nullptr) return false;
  for (size_t idx : frames_in_order) {
    if (idx >= num_frames_before) {
      fprintf(stderr,
              "jxltran: --set-frame-blends remap: keep-list index %" PRIuS " out "
              "of range (codestream had %" PRIuS " frames before keep)\n",
              idx, num_frames_before);
      return false;
    }
  }
  // A frame kept more than once gets the override on every copy.
  std::vector<FrameBlendOverride> remapped;
  for (const FrameBlendOverride& o : *overrides) {
    if (o.frame_index >= num_frames_before) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: frame index %" PRIuS " out of range "
              "for keep remap (codestream had %" PRIuS " frames before keep)\n",
              o.frame_index, num_frames_before);
      return false;
    }
    bool found = false;
    for (size_t j = 0; j < frames_in_order.size(); ++j) {
      if (frames_in_order[j] != o.frame_index) continue;
      FrameBlendOverride c = o;
      c.frame_index = j;
      remapped.push_back(c);
      found = true;
    }
    if (!found) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: frame %" PRIuS " is not in the "
              "--keep-listed-frames keep list (cannot apply blend after "
              "reorder)\n",
              o.frame_index);
      return false;
    }
  }
  *overrides = std::move(remapped);
  return true;
}

bool ApplyFrameDurationOverrides(
    ParsedCodestream* cs,
    const std::vector<std::pair<size_t, uint32_t>>& frame_index_duration) {
  if (!cs->image.metadata.have_animation) {
    fprintf(stderr,
            "jxltran: --set-frame-durations requires an animated image "
            "(have_animation)\n");
    return false;
  }
  for (const auto& p : frame_index_duration) {
    if (p.first >= cs->frames.size()) {
      fprintf(stderr,
              "jxltran: --set-frame-durations: frame index %" PRIuS " out of "
              "range (codestream has %" PRIuS " frames)\n",
              p.first, cs->frames.size());
      return false;
    }
    FrameHeader& fh = cs->frames[p.first].frame;
    if (fh.frame_type != kFrameTypeRegular &&
        fh.frame_type != kFrameTypeSkipProgressive) {
      fprintf(stderr,
              "jxltran: --set-frame-durations: frame %" PRIuS " is not "
              "regular/skip-progressive\n",
              p.first);
      return false;
    }
    fh.duration = p.second;
  }
  return true;
}

namespace {

constexpr size_t kMaxFrameNameBytes = 4096;

}  // namespace

bool ApplySetFrameNames(
    ParsedCodestream* cs,
    const std::vector<std::pair<size_t, std::vector<uint8_t>>>&
        frame_index_name) {
  for (const auto& p : frame_index_name) {
    if (p.first >= cs->frames.size()) {
      fprintf(stderr,
              "jxltran: --set-frame-names: frame index %" PRIuS " out of range "
              "(codestream has %" PRIuS " frames)\n",
              p.first, cs->frames.size());
      return false;
    }
    FrameHeader& fh = cs->frames[p.first].frame;
    if (fh.frame_type != kFrameTypeRegular &&
        fh.frame_type != kFrameTypeSkipProgressive) {
      fprintf(stderr,
              "jxltran: --set-frame-names: frame %" PRIuS " is not "
              "regular/skip-progressive\n",
              p.first);
      return false;
    }
    if (p.second.size() > kMaxFrameNameBytes) {
      fprintf(stderr,
              "jxltran: --set-frame-names: name for frame %" PRIuS " exceeds "
              "%" PRIuS " bytes\n",
              p.first, kMaxFrameNameBytes);
      return false;
    }
    fh.name = p.second;
  }
  return true;
}

bool FrameHasAdaptiveLfSmoothingFlag(const FrameHeader& fh) {
  return (fh.frame_type == kFrameTypeRegular ||
          fh.frame_type == kFrameTypeSkipProgressive) &&
         fh.encoding == kFrameEncVarDCT && (fh.flags & kFlagUseLfFrame) == 0;
}

bool FrameAdaptiveLfSmoothingOn(const FrameHeader& fh) {
  return FrameHasAdaptiveLfSmoothingFlag(fh) &&
         (fh.flags & kFrameFlagSkipAdaptiveLfSmoothing) == 0;
}

bool ApplyAdaptiveLfSmoothing(ParsedCodestream* cs, bool on,
                              const std::vector<size_t>* only_frames,
                              std::vector<size_t>* changed, size_t* eligible) {
  changed->clear();
  *eligible = 0;
  for (size_t i = 0; i < cs->frames.size(); ++i) {
    if (only_frames != nullptr && !only_frames->empty() &&
        std::find(only_frames->begin(), only_frames->end(), i) ==
            only_frames->end()) {
      continue;
    }
    FrameHeader& fh = cs->frames[i].frame;
    if (!FrameHasAdaptiveLfSmoothingFlag(fh)) continue;
    ++*eligible;
    if (FrameAdaptiveLfSmoothingOn(fh) == on) continue;
    // Allowed on purpose, to test decoders that may support it later.
    if (on && (fh.jpeg_upsampling[0] != 0 || fh.jpeg_upsampling[1] != 0 ||
               fh.jpeg_upsampling[2] != 0)) {
      fprintf(stderr,
              "jxltran: warning: --set-lf-smoothing=on: frame %" PRIuS
              " uses chroma subsampling; current decoders (libjxl) reject "
              "adaptive LF smoothing on a non-4:4:4 frame\n",
              i);
    }
    if (on) {
      fh.flags &= ~kFrameFlagSkipAdaptiveLfSmoothing;
    } else {
      fh.flags |= kFrameFlagSkipAdaptiveLfSmoothing;
    }
    changed->push_back(i);
  }
  return true;
}

static bool FrameCoversCanvas(const FrameHeader& f, uint32_t canvas_w,
                              uint32_t canvas_h) {
  if (!f.have_crop) return true;
  const int32_t x0 =
      (f.frame_type != kFrameTypeReferenceOnly) ? UnpackSigned(f.ux0) : 0;
  const int32_t y0 =
      (f.frame_type != kFrameTypeReferenceOnly) ? UnpackSigned(f.uy0) : 0;
  return x0 <= 0 && y0 <= 0 &&
         x0 + static_cast<int32_t>(f.crop_width) >=
             static_cast<int32_t>(canvas_w) &&
         y0 + static_cast<int32_t>(f.crop_height) >=
             static_cast<int32_t>(canvas_h);
}

// Index of the first later frame still consuming |index|'s reference slot, or
// npos. A frame turned reference-only stores only its own rect instead of the
// composited canvas, so such a consumer would no longer decode. Scanning stops
// once a full-canvas frame refills the slot.
static size_t FindReferenceSlotConsumer(const ParsedCodestream& cs,
                                        size_t index) {
  const uint32_t canvas_w = cs.image.size.width;
  const uint32_t canvas_h = cs.image.size.height;
  const uint32_t slot = cs.frames[index].frame.save_as_reference;
  for (size_t j = index + 1; j < cs.frames.size(); ++j) {
    const FrameHeader& later = cs.frames[j].frame;
    if (later.frame_type == kFrameTypeLF) continue;
    const bool full = FrameCoversCanvas(later, canvas_w, canvas_h);
    // A full-canvas kReplace frame ignores its blending base entirely.
    const bool reads_base = !(later.blending_info.mode == 0 && full);
    if (reads_base && later.blending_info.source == slot) return j;
    if ((cs.frames[j].lf_global_patch_ref_slot_mask & (1u << slot)) != 0) {
      return j;
    }
    if (later.save_as_reference == slot && full) break;  // slot refilled
  }
  return static_cast<size_t>(-1);
}

// Index of the first later frame whose patch dictionary reads |index|'s
// reference slot, or npos. Patch sources must be saved before the colour
// transform, which only a reference-only or full-canvas frame can express.
static size_t FindPatchConsumer(const ParsedCodestream& cs, size_t index) {
  const uint32_t slot = cs.frames[index].frame.save_as_reference;
  for (size_t j = index + 1; j < cs.frames.size(); ++j) {
    if ((cs.frames[j].lf_global_patch_ref_slot_mask & (1u << slot)) != 0) {
      return j;
    }
    const FrameHeader& later = cs.frames[j].frame;
    const bool can_save = !later.is_last && later.frame_type != kFrameTypeLF &&
                          (later.duration == 0 || later.save_as_reference != 0);
    if (later.save_as_reference == slot && can_save) break;  // slot overwritten
  }
  return static_cast<size_t>(-1);
}

// save_before_ct as a decoder will see it: a reference-only header always
// stores the flag, a normal one only when the frame resets the canvas, and
// otherwise the decoder defaults it to false.
static bool EffectiveSaveBeforeCt(const FrameHeader& fh, uint32_t canvas_w,
                                  uint32_t canvas_h) {
  if (fh.frame_type == kFrameTypeReferenceOnly) return fh.save_before_ct;
  const bool resets_canvas = FrameCoversCanvas(fh, canvas_w, canvas_h) &&
                             fh.blending_info.mode == 0;
  const bool can_reference = !fh.is_last && fh.frame_type != kFrameTypeLF &&
                             (fh.duration == 0 || fh.save_as_reference != 0);
  return (resets_canvas && can_reference) ? fh.save_before_ct : false;
}

bool ValidateFrameTypesDecodable(const ParsedCodestream& cs) {
  if (cs.frames.empty()) return true;
  const uint32_t canvas_w = cs.image.size.width;
  const uint32_t canvas_h = cs.image.size.height;

  // A codestream ends at the frame carrying is_last; without one a decoder
  // keeps waiting for frames that never come.
  bool any_is_last = false;
  for (const FramedUnit& fu : cs.frames) {
    if (fu.frame.is_last) any_is_last = true;
  }
  if (!any_is_last) {
    fprintf(stderr,
            "jxltran: --set-frame-types: no frame is marked is_last, so the "
            "codestream would have no final frame (reference-only frames can "
            "never be last)\n");
    return false;
  }

  // libjxl refuses to run a blending stage on an xyb-encoded image that
  // carries its own ICC profile (stage_blending.cc: "Blending in unsupported
  // color space"), so every displayed frame must avoid needing one.
  const bool blending_unsupported =
      cs.image.metadata.xyb_encoded &&
      cs.image.metadata.colour_encoding.want_icc;
  if (blending_unsupported) {
    for (size_t i = 0; i < cs.frames.size(); ++i) {
      const FrameHeader& fh = cs.frames[i].frame;
      // Only a frame this run turned into a displayed one: a frame that
      // already needed blending was already whatever it was.
      if (!cs.frames[i].frame_type_changed ||
          cs.frames[i].frame_type_before != kFrameTypeReferenceOnly) {
        continue;
      }
      if (fh.frame_type != kFrameTypeRegular &&
          fh.frame_type != kFrameTypeSkipProgressive) {
        continue;
      }
      if (!fh.have_crop && fh.blending_info.mode == 0) continue;
      fprintf(stderr,
              "jxltran: --set-frame-types: frame %" PRIuS
              " would be displayed and needs blending (%s), but this image is "
              "xyb-encoded with its own ICC profile, which libjxl cannot blend "
              "in; the output would not decode. A displayed frame here must "
              "cover the canvas exactly with blend=replace -- to view this "
              "frame on its own, add --keep-listed-frames --keep-frames=%" PRIuS
              " --crop=%ux%u+0+0\n",
              i, fh.have_crop ? "it does not cover the canvas" : "blend mode",
              i, fh.have_crop ? fh.crop_width : canvas_w,
              fh.have_crop ? fh.crop_height : canvas_h);
      if (fh.have_crop) {
        // Machine-readable retry hint for front ends (see web-demo).
        fprintf(stderr, "jxltran: suggest-args: --crop=%ux%u+0+0\n",
                fh.crop_width, fh.crop_height);
      }
      return false;
    }
  }

  // libjxl cannot blend a post-colour-transform frame over a reference slot
  // holding XYB pixels (stage_blending.cc: "Trying to blend XYB reference
  // frame"). Only flag slots a retyped frame now fills, so pre-existing
  // arrangements are left alone.
  for (size_t j = 0; j < cs.frames.size(); ++j) {
    const FrameHeader& fj = cs.frames[j].frame;
    if (fj.frame_type != kFrameTypeRegular &&
        fj.frame_type != kFrameTypeSkipProgressive) {
      continue;
    }
    if (!fj.have_crop && fj.blending_info.mode == 0) continue;  // no blending
    const uint32_t slot = fj.blending_info.source;
    for (ssize_t k = static_cast<ssize_t>(j) - 1; k >= 0; --k) {
      const size_t ki = static_cast<size_t>(k);
      const FrameHeader& fk = cs.frames[ki].frame;
      const bool can_save = !fk.is_last && fk.frame_type != kFrameTypeLF &&
                            (fk.duration == 0 || fk.save_as_reference != 0);
      if (!can_save || fk.save_as_reference != slot) continue;
      if (cs.frames[ki].frame_type_changed &&
          EffectiveSaveBeforeCt(fk, canvas_w, canvas_h)) {
        fprintf(stderr,
                "jxltran: --set-frame-types: frame %" PRIuS " blends over "
                "reference slot %u, which frame %" PRIuS " now fills with XYB "
                "(pre-colour-transform) pixels; libjxl cannot blend those and "
                "the output would not decode. Every later frame blending from "
                "slot %u has to be dropped or retyped as well.\n",
                j, slot, ki, slot);
        return false;
      }
      break;  // nearest earlier saver decides
    }
  }

  for (size_t i = 0; i < cs.frames.size(); ++i) {
    const FrameHeader& fh = cs.frames[i].frame;
    if (!cs.frames[i].frame_type_changed) continue;
    if (fh.frame_type == kFrameTypeLF) continue;
    const bool covers = FrameCoversCanvas(fh, canvas_w, canvas_h);
    if (covers) continue;

    if (fh.frame_type == kFrameTypeReferenceOnly) {
      // Stores only its own rect, so a later blend from that slot has no
      // canvas-sized base to work from.
      const size_t consumer = FindReferenceSlotConsumer(cs, i);
      if (consumer != static_cast<size_t>(-1)) {
        fprintf(stderr,
                "jxltran: --set-frame-types: frame %" PRIuS " is not "
                "full-canvas, so as a reference-only frame it stores only its "
                "own %ux%u rect in reference slot %u, but frame %" PRIuS
                " still reads that slot; the output would not decode\n",
                i, fh.crop_width, fh.crop_height, fh.save_as_reference,
                consumer);
        return false;
      }
    } else if (!EffectiveSaveBeforeCt(fh, canvas_w, canvas_h)) {
      // Patches require an XYB (pre-colour-transform) source, which a partial
      // normal frame has no bitstream room to declare.
      const size_t consumer = FindPatchConsumer(cs, i);
      if (consumer != static_cast<size_t>(-1)) {
        fprintf(stderr,
                "jxltran: --set-frame-types: frame %" PRIuS " is a %ux%u patch "
                "source for frame %" PRIuS " (reference slot %u). A partial "
                "regular frame cannot be saved before the colour transform, "
                "which patches require, so the output would not decode. Drop "
                "frame %" PRIuS " too (e.g. --keep-frames=%" PRIuS ").\n",
                i, fh.crop_width, fh.crop_height, consumer,
                fh.save_as_reference, consumer, i);
        return false;
      }
    }
  }
  return true;
}

bool ApplySetFrameTypes(ParsedCodestream* cs,
                        const std::vector<FrameTypeChange>& changes) {
  for (const auto& ch : changes) {
    const std::pair<size_t, uint32_t> p(ch.frame_index, ch.new_type);
    if (p.first >= cs->frames.size()) {
      fprintf(stderr,
              "jxltran: --set-frame-types: frame index %" PRIuS " out of range "
              "(codestream has %" PRIuS " frames)\n",
              p.first, cs->frames.size());
      return false;
    }
    const uint32_t new_type = p.second;
    if (new_type == kFrameTypeLF) {
      fprintf(stderr,
              "jxltran: --set-frame-types: cannot convert frame %" PRIuS " to lf "
              "(lf frames have a different TOC structure)\n",
              p.first);
      return false;
    }
    FrameHeader& fh = cs->frames[p.first].frame;
    if (fh.frame_type == kFrameTypeLF) {
      fprintf(stderr,
              "jxltran: --set-frame-types: cannot convert lf frame %" PRIuS
              " to another type (different TOC structure)\n",
              p.first);
      return false;
    }
    if (fh.frame_type == new_type) continue;
    if (!cs->frames[p.first].frame_type_changed) {
      cs->frames[p.first].frame_type_changed = true;
      cs->frames[p.first].frame_type_before = fh.frame_type;
    }
    const bool covers_canvas =
        FrameCoversCanvas(fh, cs->image.size.width, cs->image.size.height);
    if (new_type == kFrameTypeReferenceOnly) {
      // A reference-only header stores no pass count, so a decoder assumes one
      // pass and would read the wrong number of TOC entries.
      if (fh.passes.num_passes != 1) {
        fprintf(stderr,
                "jxltran: --set-frame-types: frame %" PRIuS " has %u passes; "
                "reference-only frames store no pass count, so its TOC could "
                "not be read back\n",
                p.first, fh.passes.num_passes);
        return false;
      }
      // reference-only frames are never is_last.
      fh.is_last = false;
      // A reference-only frame stores no origin, so a decoder sees it at (0,0).
      // libjxl rejects one smaller than the canvas unless it is saved before
      // the colour transform; its own patch encoder always sets this.
      if (!covers_canvas) fh.save_before_ct = true;
    } else if (fh.have_crop && fh.crop_width == cs->image.size.width &&
               fh.crop_height == cs->image.size.height &&
               UnpackSigned(fh.ux0) == 0 && UnpackSigned(fh.uy0) == 0) {
      // A displayed frame that exactly covers the canvas needs no crop bundle,
      // and without one libjxl can skip blending (blending.cc NeedsBlending),
      // which an xyb-encoded image with its own ICC profile cannot do at all.
      fh.have_crop = false;
    }
    fh.frame_type = new_type;
    fh.rf_reencode = true;
    // Header fields a reference-only frame cannot carry, restored by undo.
    if (ch.has_is_last) fh.is_last = ch.is_last;
    if (ch.has_save_before_ct) fh.save_before_ct = ch.save_before_ct;
    if (ch.has_blend_mode) fh.blending_info.mode = ch.blend_mode;
    if (ch.has_blend_source) fh.blending_info.source = ch.blend_source;
    if (ch.has_alpha_channel) {
      fh.blending_info.alpha_channel = ch.alpha_channel;
    }
    if (ch.has_clamp) fh.blending_info.clamp = ch.clamp;
    if (ch.has_duration) fh.duration = ch.duration;
    if (ch.has_origin) {
      fh.ux0 = PackSigned(ch.x0);
      fh.uy0 = PackSigned(ch.y0);
      fh.have_crop = true;
    }
  }
  return true;
}

namespace {

// Sets is_last on the last frame. A frame now followed by a different frame
// than before (|order[i]| indexes the |n_in| input frames) gets its
// save_as_reference re-derived so reference slots line up with the new
// decode order (see ApplyKeepListedFrames); a frame that keeps its successor
// keeps its slot, so encoder choices such as not saving a frame survive.
void RecomputeKeptFrameTails(std::vector<FrameHeader*>* frames,
                             const std::vector<size_t>& order, size_t n_in,
                             uint32_t canvas_w, uint32_t canvas_h,
                             bool have_animation) {
  std::vector<FrameHeader*>& fs = *frames;
  for (size_t i = 0; i < fs.size(); ++i) {
    FrameHeader& fh = *fs[i];
    if (fh.frame_type == kFrameTypeLF ||
        fh.frame_type == kFrameTypeReferenceOnly) {
      continue;
    }
    const bool last = (i + 1 == fs.size());
    fh.is_last = last;
    if (last) {
      fh.save_as_reference = 0;
      continue;
    }
    if (order[i] + 1 < n_in && order[i + 1] == order[i] + 1) continue;
    const FrameHeader& nfh = *fs[i + 1];
    uint32_t slot = fh.save_as_reference & 3u;
    if (nfh.frame_type == kFrameTypeRegular ||
        nfh.frame_type == kFrameTypeSkipProgressive) {
      const bool partial_next =
          FrameNeedsBlendingSourceField(nfh, canvas_w, canvas_h);
      if (nfh.blending_info.mode != 0u || partial_next) {
        slot = nfh.blending_info.source & 3u;
      }
    }
    fh.save_as_reference = slot;
    if (have_animation && fh.duration != 0 && fh.save_as_reference == 0) {
      fh.save_as_reference = 1u;
    }
  }
}

constexpr size_t kNoFrame = static_cast<size_t>(-1);

// What one frame reads from the reference slots: the frame (by source index,
// or kNoFrame for an empty slot) that last filled its blending base and each
// slot its patches use.
struct SlotReads {
  bool reads_base = false;
  uint32_t base_slot = 0;
  size_t base_from = kNoFrame;
  uint32_t patch_mask = 0;
  std::array<size_t, kNumReferenceSlots> patch_from{};
};

// |ids[i]| names frame i (its source index); |patch_masks[i]| is its
// lf_global_patch_ref_slot_mask. Simulates which frame fills which reference
// slot, in decode order.
std::vector<SlotReads> CollectSlotReads(
    const std::vector<const FrameHeader*>& frames,
    const std::vector<uint32_t>& patch_masks, const std::vector<size_t>& ids,
    uint32_t canvas_w, uint32_t canvas_h) {
  std::array<size_t, kNumReferenceSlots> slot_frame;
  slot_frame.fill(kNoFrame);
  std::vector<SlotReads> out(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) {
    const FrameHeader& fh = *frames[i];
    if (fh.frame_type == kFrameTypeLF) continue;
    SlotReads& r = out[i];
    if (fh.frame_type != kFrameTypeReferenceOnly) {
      const bool full = FrameCoversCanvas(fh, canvas_w, canvas_h);
      r.reads_base = !(fh.blending_info.mode == 0 && full);
      r.base_slot = fh.blending_info.source & 3u;
      r.base_from = slot_frame[r.base_slot];
    }
    r.patch_mask = patch_masks[i];
    r.patch_from.fill(kNoFrame);
    for (size_t s = 0; s < kNumReferenceSlots; ++s) {
      if (r.patch_mask & (1u << s)) r.patch_from[s] = slot_frame[s];
    }
    const bool can_save = !fh.is_last &&
                          (fh.duration == 0 || fh.save_as_reference != 0);
    if (can_save) slot_frame[fh.save_as_reference & 3u] = ids[i];
  }
  return out;
}

std::vector<SlotReads> CollectSlotReads(const std::vector<FramedUnit>& frames,
                                        const std::vector<size_t>& ids,
                                        uint32_t canvas_w, uint32_t canvas_h) {
  std::vector<const FrameHeader*> hs;
  std::vector<uint32_t> masks;
  for (const FramedUnit& fu : frames) {
    hs.push_back(&fu.frame);
    masks.push_back(fu.lf_global_patch_ref_slot_mask);
  }
  return CollectSlotReads(hs, masks, ids, canvas_w, canvas_h);
}

// After RecomputeKeptFrameTails: a re-derived save_as_reference is right for
// a delta animation (each frame drawn over the previous one), but wrong when
// the next frame read its base from an earlier frame that is still there
// (e.g. a background saved once, with every frame blending over it). For
// each frame whose slot changed, put back its input slot when that makes
// more kept frames read the same (non-empty) input frame as in the input.
void KeepInputSlotsWhereBetter(const std::vector<FramedUnit>& in,
                               std::vector<FrameHeader*>* out_hs,
                               const std::vector<uint32_t>& out_masks,
                               const std::vector<size_t>& order,
                               uint32_t canvas_w, uint32_t canvas_h) {
  std::vector<size_t> in_ids(in.size());
  for (size_t i = 0; i < in.size(); ++i) in_ids[i] = i;
  const std::vector<SlotReads> before =
      CollectSlotReads(in, in_ids, canvas_w, canvas_h);
  std::vector<const FrameHeader*> hs(out_hs->begin(), out_hs->end());
  auto matching = [&]() {
    const std::vector<SlotReads> after =
        CollectSlotReads(hs, out_masks, order, canvas_w, canvas_h);
    size_t n = 0;
    for (size_t j = 0; j < after.size(); ++j) {
      const SlotReads& a = after[j];
      const SlotReads& b = before[order[j]];
      // Only reads of an actual frame count: a frame that blended over an
      // empty slot is the bottom of a layer stack, and restacking layers
      // should put it over whatever now comes before it.
      if (a.reads_base && b.base_from != kNoFrame &&
          a.base_from == b.base_from) {
        ++n;
      }
      for (uint32_t s = 0; s < kNumReferenceSlots; ++s) {
        if ((a.patch_mask & (1u << s)) && b.patch_from[s] != kNoFrame &&
            a.patch_from[s] == b.patch_from[s]) {
          ++n;
        }
      }
    }
    return n;
  };
  size_t best = matching();
  for (size_t i = 0; i < out_hs->size(); ++i) {
    FrameHeader& fh = *(*out_hs)[i];
    if (fh.frame_type == kFrameTypeLF ||
        fh.frame_type == kFrameTypeReferenceOnly || fh.is_last) {
      continue;
    }
    const uint32_t was = in[order[i]].frame.save_as_reference;
    const uint32_t now = fh.save_as_reference;
    if (now == was) continue;
    fh.save_as_reference = was;
    const size_t m = matching();
    if (m > best) {
      best = m;
    } else {
      fh.save_as_reference = now;
    }
  }
}

std::string SourceFrameName(size_t id) {
  if (id == kNoFrame) return "nothing (empty slot)";
  char b[48];
  snprintf(b, sizeof(b), "input frame %" PRIuS, id);
  return b;
}

// Warns about kept frames that now read a reference slot filled by a
// different frame than in the input, where that changes the decoded image
// beyond the intended restacking: an empty base that is now filled (or the
// reverse), a partial / additive / multiplicative frame (a delta over the
// previous frame), or patches.
void WarnChangedSlotReads(const std::vector<FramedUnit>& src,
                          const std::vector<FramedUnit>& out,
                          const std::vector<size_t>& order, uint32_t canvas_w,
                          uint32_t canvas_h) {
  std::vector<size_t> src_ids(src.size());
  for (size_t i = 0; i < src.size(); ++i) src_ids[i] = i;
  const std::vector<SlotReads> before =
      CollectSlotReads(src, src_ids, canvas_w, canvas_h);
  const std::vector<SlotReads> after =
      CollectSlotReads(out, order, canvas_w, canvas_h);
  size_t warned = 0;
  constexpr size_t kMaxWarnings = 8;
  auto warn = [&](size_t j, const char* what, uint32_t slot, size_t was,
                  size_t now) {
    if (++warned > kMaxWarnings) return;
    fprintf(stderr,
            "jxltran: warning: --keep-frames: output frame %" PRIuS
            " (input frame %" PRIuS ") %s reference slot %u, which now holds "
            "%s instead of %s; it may decode differently\n",
            j, order[j], what, static_cast<unsigned>(slot),
            SourceFrameName(now).c_str(),
            SourceFrameName(was).c_str());
  };
  for (size_t j = 0; j < out.size(); ++j) {
    const SlotReads& a = after[j];
    const SlotReads& b = before[order[j]];
    const FrameHeader& fh = out[j].frame;
    if (a.reads_base && a.base_from != b.base_from) {
      const uint32_t mode = fh.blending_info.mode;
      const bool layer_blend = (mode == 2u || mode == 3u) &&
                               a.base_from != kNoFrame &&
                               b.base_from != kNoFrame;
      if (!layer_blend) {
        const bool full = FrameCoversCanvas(fh, canvas_w, canvas_h);
        const char* what = (mode == 0u && !full)
                               ? "is a partial update over"
                               : (mode == 1u || mode == 4u)
                                     ? "adds to / multiplies"
                                     : "blends over";
        warn(j, what, a.base_slot, b.base_from, a.base_from);
      }
    }
    for (uint32_t s = 0; s < kNumReferenceSlots; ++s) {
      if ((a.patch_mask & (1u << s)) && a.patch_from[s] != b.patch_from[s]) {
        warn(j, "takes patches from", s, b.patch_from[s], a.patch_from[s]);
      }
    }
  }
  if (warned > kMaxWarnings) {
    fprintf(stderr,
            "jxltran: warning: --keep-frames: %" PRIuS
            " more frames read changed reference slots\n",
            warned - kMaxWarnings);
  }
}

}  // namespace

bool ApplyKeepListedFrames(ParsedCodestream* cs,
                           const std::vector<size_t>& frames_in_order,
                           bool* out_changed, KeepReorderUndoSpec* undo_out,
                           bool warn_dependencies) {
  if (undo_out) undo_out->clear();
  if (out_changed) *out_changed = false;
  if (frames_in_order.empty()) {
    fprintf(stderr,
            "jxltran: --keep-listed-frames requires a non-empty --keep-frames or "
            "--frames list\n");
    return false;
  }
  const size_t n_src_frames = cs->frames.size();
  const std::vector<size_t>& order = frames_in_order;
  for (size_t idx : order) {
    if (idx >= n_src_frames) {
      fprintf(stderr,
              "jxltran: --frames/--keep-frames: index %" PRIuS " out of range "
              "(codestream has "
              "%" PRIuS " frames)\n",
              idx, n_src_frames);
      return false;
    }
  }

  bool identity_ordered = order.size() == n_src_frames;
  if (identity_ordered) {
    for (size_t i = 0; i < order.size(); ++i) {
      if (order[i] != i) {
        identity_ordered = false;
        break;
      }
    }
  }

  // Undo keeps the first occurrence of each source frame, so it needs every
  // source frame to be present.
  std::vector<size_t> first_pos(n_src_frames, kNoFrame);
  for (size_t j = 0; j < order.size(); ++j) {
    if (first_pos[order[j]] == kNoFrame) first_pos[order[j]] = j;
  }
  bool all_kept = true;
  for (size_t p : first_pos) {
    if (p == kNoFrame) all_kept = false;
  }

  std::vector<FramedUnit> src = std::move(cs->frames);
  std::vector<FramedUnit> out;
  out.reserve(order.size());
  for (size_t idx : order) {
    out.push_back(src[idx]);
  }
  cs->frames = std::move(out);

  const uint32_t last_ft = cs->frames.back().frame.frame_type;
  if (last_ft != kFrameTypeRegular && last_ft != kFrameTypeSkipProgressive) {
    fprintf(stderr,
            "jxltran: --keep-listed-frames: the last kept frame must be "
            "regular or skip-progressive (got frame_type=%u)\n",
            static_cast<unsigned>(last_ft));
    return false;
  }

  const uint32_t canvas_w = cs->image.size.width;
  const uint32_t canvas_h = cs->image.size.height;
  const bool have_animation = cs->image.metadata.have_animation;

  {
    std::vector<FrameHeader*> hs;
    for (FramedUnit& fu : cs->frames) hs.push_back(&fu.frame);
    RecomputeKeptFrameTails(&hs, order, n_src_frames, canvas_w, canvas_h,
                            have_animation);
    std::vector<uint32_t> masks;
    for (const FramedUnit& fu : cs->frames) {
      masks.push_back(fu.lf_global_patch_ref_slot_mask);
    }
    KeepInputSlotsWhereBetter(src, &hs, masks, order, canvas_w, canvas_h);
  }

  if (warn_dependencies && !identity_ordered) {
    WarnChangedSlotReads(src, cs->frames, order, canvas_w, canvas_h);
  }

  auto tail_differs = [](const FrameHeader& x, const FrameHeader& y) {
    if (x.frame_type == kFrameTypeLF ||
        x.frame_type == kFrameTypeReferenceOnly) {
      return false;
    }
    return x.is_last != y.is_last ||
           (!x.is_last && x.save_as_reference != y.save_as_reference);
  };

  if (undo_out && all_kept) {
    undo_out->forward_order = order;
    undo_out->headers_before.reserve(n_src_frames);
    for (const FramedUnit& fu : src) {
      undo_out->headers_before.push_back(fu.frame);
    }
    // Run the undo's own reorder on the new headers to see which tails it
    // would not restore.
    std::vector<FrameHeader> sim;
    sim.reserve(n_src_frames);
    for (size_t i = 0; i < n_src_frames; ++i) {
      sim.push_back(cs->frames[first_pos[i]].frame);
    }
    std::vector<FrameHeader*> hs;
    std::vector<uint32_t> masks;
    for (size_t i = 0; i < n_src_frames; ++i) {
      hs.push_back(&sim[i]);
      masks.push_back(cs->frames[first_pos[i]].lf_global_patch_ref_slot_mask);
    }
    RecomputeKeptFrameTails(&hs, first_pos, order.size(), canvas_w, canvas_h,
                            have_animation);
    KeepInputSlotsWhereBetter(cs->frames, &hs, masks, first_pos, canvas_w,
                              canvas_h);
    undo_out->tail_fix.assign(n_src_frames, 0);
    for (size_t i = 0; i < n_src_frames; ++i) {
      if (tail_differs(src[i].frame, sim[i])) undo_out->tail_fix[i] = 1;
    }
  }

  if (out_changed) {
    bool diff = !identity_ordered;
    for (size_t j = 0; !diff && j < cs->frames.size(); ++j) {
      diff = tail_differs(src[order[j]].frame, cs->frames[j].frame);
    }
    *out_changed = diff;
  }
  return true;
}

namespace {

bool ImageHeadersAppendCompatible(const ImageHeader& a, const ImageHeader& b,
                                  std::string* err) {
  const ImageMetadata& ma = a.metadata;
  const ImageMetadata& mb = b.metadata;
  if (ma.num_extra != mb.num_extra) {
    *err = "extra channel count mismatch";
    return false;
  }
  if (ma.xyb_encoded != mb.xyb_encoded) {
    *err = "xyb_encoded mismatch (need both XYB or both non-XYB)";
    return false;
  }
  if (!ma.xyb_encoded) {
    if (ma.bit_depth.bits_per_sample != mb.bit_depth.bits_per_sample ||
        ma.bit_depth.float_sample != mb.bit_depth.float_sample ||
        ma.bit_depth.exp_bits != mb.bit_depth.exp_bits) {
      *err = "main bit_depth mismatch (required when not XYB)";
      return false;
    }
  }
  return true;
}

// When the merged image header canvas is larger than |file_canvas| in either
// dimension, regular / skip-progressive frames that still use implicit
// full-canvas framing (!have_crop) must get an explicit crop so the encoded
// extent stays WxH at origin (0,0) on the larger canvas.
static void AppendMaterializeDefaultFrameCrops(std::vector<FramedUnit>* frames,
                                               uint32_t file_canvas_w,
                                               uint32_t file_canvas_h,
                                               uint32_t merged_w,
                                               uint32_t merged_h) {
  if (file_canvas_w >= merged_w && file_canvas_h >= merged_h) return;
  for (FramedUnit& fu : *frames) {
    FrameHeader* fh = &fu.frame;
    if (fh->frame_type != kFrameTypeRegular &&
        fh->frame_type != kFrameTypeSkipProgressive) {
      continue;
    }
    if (fh->have_crop) continue;
    fh->have_crop = true;
    fh->ux0 = PackSigned(0);
    fh->uy0 = PackSigned(0);
    fh->crop_width = file_canvas_w;
    fh->crop_height = file_canvas_h;
  }
}

void ShiftFramedUnitForAppend(FramedUnit* fu, int64_t byte_delta) {
  if (byte_delta < 0) {
    return;
  }
  const size_t bit_delta = static_cast<size_t>(byte_delta) * 8u;
  fu->original_frame_byte_offset =
      static_cast<size_t>(static_cast<int64_t>(fu->original_frame_byte_offset) +
                          byte_delta);
  if (fu->lf_global_noise_lut_abs_valid) {
    fu->lf_global_noise_lut_abs_bit += bit_delta;
  }
  if (fu->lf_global_spline_region_valid) {
    fu->lf_global_spline_region_abs_start_bit += bit_delta;
    fu->lf_global_spline_region_abs_end_bit += bit_delta;
  }
  if (fu->photon_noise_edit) {
    fu->photon_noise_patch_abs_bit += bit_delta;
  }
}

}  // namespace

// 42×3 modular zeros, single group; bare codestream. Base64 "/woQAFIASAgGAQAMAEsgGA==".
static constexpr uint8_t kBuiltinDummyTailCodestream[] = {
    0xff, 0x0a, 0x10, 0x00, 0x52, 0x00, 0x48, 0x08,
    0x06, 0x01, 0x00, 0x0c, 0x00, 0x4b, 0x20, 0x18,
};

static bool IsBuiltinDummyTailCodestreamBytes(const std::vector<uint8_t>& cs) {
  return cs.size() == sizeof(kBuiltinDummyTailCodestream) &&
         std::memcmp(cs.data(), kBuiltinDummyTailCodestream,
                     sizeof(kBuiltinDummyTailCodestream)) == 0;
}

std::vector<uint8_t> BuiltinAppendDummyTailCodestream() {
  return std::vector<uint8_t>(
      kBuiltinDummyTailCodestream,
      kBuiltinDummyTailCodestream + sizeof(kBuiltinDummyTailCodestream));
}

bool AppendCodestreamMerge(const std::vector<uint8_t>& primary_cs,
                            const std::vector<uint8_t>& append_cs,
                            std::vector<uint8_t>* merged_out, std::string* err,
                            bool skip_header_compat) {
  merged_out->clear();
  ParsedCodestream a;
  ParsedCodestream b;
  if (!ReadCodestream(primary_cs.data(), primary_cs.size(), &a)) {
    *err = "failed to parse primary codestream";
    return false;
  }
  if (!ReadCodestream(append_cs.data(), append_cs.size(), &b)) {
    *err = "failed to parse append codestream";
    return false;
  }
  if (a.frames.empty() || b.frames.empty()) {
    *err = "empty frame list";
    return false;
  }
  if (!skip_header_compat) {
    if (!ImageHeadersAppendCompatible(a.image, b.image, err)) {
      return false;
    }
  }
  const uint32_t aw = a.image.size.width;
  const uint32_t ah = a.image.size.height;
  const uint32_t bw = b.image.size.width;
  const uint32_t bh = b.image.size.height;
  const uint32_t merged_w = std::max(aw, bw);
  const uint32_t merged_h = std::max(ah, bh);
  AppendMaterializeDefaultFrameCrops(&a.frames, aw, ah, merged_w, merged_h);
  AppendMaterializeDefaultFrameCrops(&b.frames, bw, bh, merged_w, merged_h);

  const uint32_t ft_last = a.frames.back().frame.frame_type;
  if (ft_last == kFrameTypeLF || ft_last == kFrameTypeReferenceOnly) {
    *err =
        "primary codestream's last frame must be regular or skip-progressive";
    return false;
  }
  if (!b.frames.back().frame.is_last) {
    *err = "append codestream has no terminal is_last frame";
    return false;
  }
  const size_t cut_b = b.frames[0].original_frame_byte_offset;
  if (cut_b > append_cs.size()) {
    *err = "invalid first-frame offset in append codestream";
    return false;
  }
  const int64_t byte_delta =
      static_cast<int64_t>(primary_cs.size()) - static_cast<int64_t>(cut_b);
  if (byte_delta < 0) {
    *err = "invalid append layout (negative offset delta)";
    return false;
  }

  std::vector<uint8_t> combined;
  combined.reserve(primary_cs.size() + (append_cs.size() - cut_b));
  combined.insert(combined.end(), primary_cs.begin(), primary_cs.end());
  combined.insert(combined.end(), append_cs.begin() + cut_b,
                  append_cs.end());

  ParsedCodestream merged;
  merged.image = a.image;
  merged.image.size.width = merged_w;
  merged.image.size.height = merged_h;
  a.frames.back().frame.is_last = false;
  merged.frames = std::move(a.frames);
  merged.frames.reserve(merged.frames.size() + b.frames.size());
  for (size_t i = 0; i < b.frames.size(); ++i) {
    FramedUnit fu = b.frames[i];
    ShiftFramedUnitForAppend(&fu, byte_delta);
    merged.frames.push_back(std::move(fu));
  }
  // Standalone dummy is full-canvas replace (no source bits). After merge the
  // frame becomes a partial overlay on a larger canvas. kAdd with source 1
  // adds the zero patch to reference slot 1; that slot must hold the composited
  // image from the previous frame, so force the former primary tail to
  // save_as_reference=1 when it was is_last (otherwise nothing valid is in slot 1).
  if (IsBuiltinDummyTailCodestreamBytes(append_cs)) {
    if (merged.frames.size() < 2) {
      *err = "internal error: builtin dummy append without prior frame";
      return false;
    }
    FramedUnit& prev = merged.frames[merged.frames.size() - 2];
    FrameHeader* pfh = &prev.frame;
    if (pfh->frame_type == kFrameTypeRegular ||
        pfh->frame_type == kFrameTypeSkipProgressive) {
      pfh->save_as_reference = 1;
    }
    FrameHeader* fh = &merged.frames.back().frame;
    if (fh->frame_type == kFrameTypeRegular ||
        fh->frame_type == kFrameTypeSkipProgressive) {
      fh->blending_info.mode = 1;  // kAdd
      fh->blending_info.source = 1;
    }
  }
  if (!merged.frames.back().frame.is_last) {
    *err = "internal error: merged last frame is not is_last";
    return false;
  }
  if (!WriteCodestream(merged, combined.data(), merged_out)) {
    *err = "failed to rewrite merged codestream";
    return false;
  }
  return true;
}

}  // namespace jxltran
