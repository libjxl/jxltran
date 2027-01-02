// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "reversible_undo.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <vector>

#include "bits.h"
#include "codestream.h"
#include "frame_header.h"
#include "operations.h"
#include "orientation_compose.h"
#include "opsin_adjust.h"
#include "printf_macros.h"
#include "restoration_filter.h"

namespace jxltran {

namespace {

static const char* ExtraChannelTypeToCliSlug(ExtraChannelType t) {
  switch (t) {
    case ExtraChannelType::kAlpha:
      return "alpha";
    case ExtraChannelType::kDepth:
      return "depth";
    case ExtraChannelType::kSpotColour:
      return "spot";
    case ExtraChannelType::kSelectionMask:
      return "selection";
    case ExtraChannelType::kBlack:
      return "black";
    case ExtraChannelType::kCFA:
      return "cfa";
    case ExtraChannelType::kThermal:
      return "thermal";
    case ExtraChannelType::kNonOptional:
      return "nonoptional";
    case ExtraChannelType::kOptional:
      return "optional";
    default:
      return nullptr;
  }
}

// Appends a single ` --set-extra-channel=INDEX:...` that restores |ec|.
static bool AppendSetExtraChannelRestoreToCmd(size_t index,
                                               const ExtraChannelInfo& ec,
                                               std::string* cmd) {
  std::string spec;
  char ib[48];
  snprintf(ib, sizeof(ib), "%" PRIuS ":", index);
  spec += ib;
  if (ec.d_alpha) {
    spec += "d_alpha=1";
    cmd->append(" --set-extra-channel=");
    cmd->append(spec);
    return true;
  }
  spec += "d_alpha=0";
  const char* slug = ExtraChannelTypeToCliSlug(ec.type);
  if (!slug) return false;
  char bitsbuf[160];
  snprintf(bitsbuf, sizeof(bitsbuf), ",type=%s,bits=%" PRIu32 ",float=%d",
           slug, ec.bit_depth.bits_per_sample, ec.bit_depth.float_sample ? 1 : 0);
  spec += bitsbuf;
  if (ec.bit_depth.float_sample) {
    char expbuf[40];
    snprintf(expbuf, sizeof(expbuf), ",exp=%" PRIu32, ec.bit_depth.exp_bits);
    spec += expbuf;
  }
  if (ec.type == ExtraChannelType::kAlpha) {
    char abuf[32];
    snprintf(abuf, sizeof(abuf), ",assoc=%d", ec.alpha_associated ? 1 : 0);
    spec += abuf;
  }
  if (!ec.name.empty()) {
    spec += ",name_hex=";
    for (uint8_t c : ec.name) {
      char hx[4];
      snprintf(hx, sizeof(hx), "%02x", static_cast<unsigned>(c));
      spec += hx;
    }
  }
  if (ec.type == ExtraChannelType::kSpotColour) {
    char sp[384];
    snprintf(sp, sizeof(sp),
             ",spot_r=%.17g,spot_g=%.17g,spot_b=%.17g,spot_solidity=%.17g",
             static_cast<double>(F16BitsToFloat(ec.spot_red)),
             static_cast<double>(F16BitsToFloat(ec.spot_green)),
             static_cast<double>(F16BitsToFloat(ec.spot_blue)),
             static_cast<double>(F16BitsToFloat(ec.spot_solidity)));
    spec += sp;
  }
  if (ec.type == ExtraChannelType::kCFA) {
    char cf[48];
    snprintf(cf, sizeof(cf), ",cfa=%" PRIu32, ec.cfa_channel);
    spec += cf;
  }
  cmd->append(" --set-extra-channel=");
  cmd->append(spec);
  return true;
}

std::string ShellQuotePath(const char* s) {
  std::string out;
  out.push_back('\'');
  for (const char* p = s; *p; ++p) {
    if (*p == '\'') {
      out += "'\\''";
    } else {
      out.push_back(*p);
    }
  }
  out.push_back('\'');
  return out;
}

std::string HexLowerFromUtf8(const std::vector<uint8_t>& bytes) {
  static const char kHex[] = "0123456789abcdef";
  std::string h;
  h.reserve(bytes.size() * 2);
  for (uint8_t b : bytes) {
    h.push_back(kHex[b >> 4]);
    h.push_back(kHex[b & 15]);
  }
  return h;
}

// Even-length all-hex-ASCII names would parse as hex if emitted literally
// (e.g. "6809" vs UTF-8 for U+6809); force hex for those.
bool NameBytesAmbiguousEvenHexAscii(const std::vector<uint8_t>& name) {
  if (name.empty() || (name.size() % 2) != 0) return false;
  for (uint8_t b : name) {
    if (!std::isxdigit(static_cast<unsigned char>(b))) return false;
  }
  return true;
}

// Printable ASCII (33–126) safe as an unquoted INDEX:NAME token; comma/colon
// break pair parsing; space requires "" (see AppendFrameNameTokenForUndo).
bool NameBytesEmitAsUndoUnquotedLiteral(const std::vector<uint8_t>& name) {
  if (name.empty()) return false;
  for (uint8_t b : name) {
    if (b < 33 || b > 126) return false;
    if (b == ',' || b == ':') return false;
  }
  return !NameBytesAmbiguousEvenHexAscii(name);
}

bool NameBytesEmitAsUndoQuotedAscii(const std::vector<uint8_t>& name) {
  if (name.empty()) return false;
  for (uint8_t b : name) {
    if (b < 32 || b > 126) return false;
  }
  return !NameBytesEmitAsUndoUnquotedLiteral(name);
}

// |ApplyFrameBlendOverrides| mirrors the main row onto every extra channel, so a
// single |--set-frame-blends| argv cannot invert a prior state where EC rows
// differed from main. |VerifyRoundtripCodestream| still restores exactly via
// |ApplyFrameBlendExactRestore|.
bool ExtraChannelBlendingMatchesMain(
    const FrameBlendingInfo& main,
    const std::vector<FrameBlendingInfo>& ec) {
  for (const FrameBlendingInfo& bi : ec) {
    if (bi.mode != main.mode || bi.alpha_channel != main.alpha_channel ||
        bi.clamp != main.clamp || bi.source != main.source) {
      return false;
    }
  }
  return true;
}

void AppendFrameNameTokenForUndo(std::string* cmd,
                                 const std::vector<uint8_t>& name) {
  if (name.empty()) return;
  if (NameBytesEmitAsUndoUnquotedLiteral(name)) {
    for (uint8_t b : name) {
      cmd->push_back(static_cast<char>(b));
    }
  } else if (NameBytesEmitAsUndoQuotedAscii(name)) {
    cmd->push_back('"');
    for (uint8_t b : name) {
      if (b == '\\' || b == '"') {
        cmd->push_back('\\');
      }
      cmd->push_back(static_cast<char>(b));
    }
    cmd->push_back('"');
  } else {
    *cmd += HexLowerFromUtf8(name);
  }
}

static const char* BlendModeSlug(uint32_t m) {
  switch (m) {
    case 0:
      return "replace";
    case 1:
      return "add";
    case 2:
      return "blend";
    case 3:
      return "alpha_weighted_add";
    case 4:
      return "mul";
    default:
      return "replace";
  }
}

bool LogicalSection0BodyByteOffsetRu(const FramedUnit& fu, size_t* out_bytes) {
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

std::string HexLowerPhoton10(const std::array<uint8_t, 10>& b) {
  std::vector<uint8_t> v(b.begin(), b.end());
  return HexLowerFromUtf8(v);
}

}  // namespace

void UndoRecorder::Reset() {
  *this = UndoRecorder();
}

void UndoRecorder::SetBoxPipelineNotReversible(const char* reason) {
  box_pipeline_ok_ = false;
  if (!block_reason_) block_reason_ = reason;
}

void UndoRecorder::SetCodestreamNotReversible(const char* reason) {
  codestream_ok_ = false;
  if (!block_reason_) block_reason_ = reason;
}

void UndoRecorder::BlockCs(const char* reason) {
  SetCodestreamNotReversible(reason);
}

void UndoRecorder::CapturePreHeader(const ParsedCodestream& parsed) {
  const ImageMetadata& m = parsed.image.metadata;
  orient_before_ = (m.orientation >= 1 && m.orientation <= 8) ? m.orientation : 1;
  orient_after_ = orient_before_;
  // Snapshot main image BitDepth for --set-bits-per-sample / --set-main-float /
  // --set-main-exp undo on any colour encoding (XYB and non-XYB).
  main_bit_depth_before_ = m.bit_depth;
  if (m.have_animation) {
    have_animation_before_ = true;
    num_loops_before_ = m.animation.num_loops;
    tps_num_before_ = m.animation.tps_numerator;
    tps_den_before_ = m.animation.tps_denominator;
  } else {
    have_animation_before_ = false;
  }
  tone_mapping_before_ = m.tone_mapping;
  image_metadata_all_default_before_ = m.all_default;
}

void UndoRecorder::NoteExtraChannelHeaderBeforeApply(
    const ParsedCodestream& pre,
    const std::vector<ExtraChannelHeaderPatch>& patches) {
  if (patches.empty()) return;
  for (const ExtraChannelHeaderPatch& p : patches) {
    if (p.index >= pre.image.metadata.ec_info.size()) continue;
    bool dup = false;
    for (const auto& prev : extra_channel_undo_) {
      if (prev.first == p.index) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    extra_channel_undo_.emplace_back(
        p.index, pre.image.metadata.ec_info[p.index]);
  }
  if (!extra_channel_undo_.empty()) {
    undo_extra_channels_ = true;
    has_any_step_ = true;
    std::sort(extra_channel_undo_.begin(), extra_channel_undo_.end(),
              [](const std::pair<size_t, ExtraChannelInfo>& a,
                 const std::pair<size_t, ExtraChannelInfo>& b) {
                return a.first < b.first;
              });
  }
}

void UndoRecorder::NoteCropApplied(uint32_t old_canvas_w, uint32_t old_canvas_h,
                                   int32_t storage_dx, int32_t storage_dy,
                                   uint32_t new_canvas_w, uint32_t new_canvas_h) {
  crop_undo_ = true;
  crop_old_w_ = old_canvas_w;
  crop_old_h_ = old_canvas_h;
  crop_storage_dx_ = storage_dx;
  crop_storage_dy_ = storage_dy;
  crop_new_w_ = new_canvas_w;
  crop_new_h_ = new_canvas_h;
  has_any_step_ = true;
}

void UndoRecorder::CaptureLoopFilterBefore(const ParsedCodestream& cs) {
  loop_filter_before_.assign(cs.frames.size(), std::string());
  for (size_t fi = 0; fi < cs.frames.size(); ++fi) {
    const FrameHeader& fh = cs.frames[fi].frame;
    if (fh.frame_type != kFrameTypeRegular &&
        fh.frame_type != kFrameTypeSkipProgressive) {
      continue;
    }
    loop_filter_before_[fi] =
        LoopFilterBundleSpec(fh.restoration, fh.encoding == kFrameEncModular);
  }
}

void UndoRecorder::FinalizeLoopFilterUndo(const ParsedCodestream& cs) {
  loop_filter_undos_.clear();
  size_t with_filter = 0;
  for (size_t fi = 0; fi < cs.frames.size() && fi < loop_filter_before_.size();
       ++fi) {
    if (loop_filter_before_[fi].empty()) continue;
    ++with_filter;
    const FrameHeader& fh = cs.frames[fi].frame;
    if (LoopFilterBundleSpec(fh.restoration, fh.encoding == kFrameEncModular) ==
        loop_filter_before_[fi]) {
      continue;
    }
    loop_filter_undos_.push_back({fi, loop_filter_before_[fi]});
  }
  if (loop_filter_undos_.empty()) return;
  loop_filter_undo_uniform_ = loop_filter_undos_.size() == with_filter;
  for (const LoopFilterUndo& u : loop_filter_undos_) {
    if (u.spec != loop_filter_undos_[0].spec) loop_filter_undo_uniform_ = false;
  }
  has_any_step_ = true;
}

void UndoRecorder::NoteOpsinRestore(const std::string& before,
                                    const std::string& after) {
  if (before == after) return;
  opsin_undo_ = true;
  opsin_restore_spec_ = before;
  has_any_step_ = true;
}

bool UndoRecorder::CaptureFrameRegionBeforeMove(
    const ParsedCodestream& parsed, size_t frame_index,
    uint32_t /*orient_before_header*/) {
  if (frame_index >= parsed.frames.size()) return false;
  const FrameHeader& fh = parsed.frames[frame_index].frame;
  FrameRegionUndo u;
  u.frame_index = frame_index;
  u.canvas_w = parsed.image.size.width;
  u.canvas_h = parsed.image.size.height;
  u.storage_w = u.canvas_w;
  u.storage_h = u.canvas_h;
  if (fh.have_crop) {
    u.old_storage_x = UnpackSigned(fh.ux0);
    u.old_storage_y = UnpackSigned(fh.uy0);
    u.storage_w = fh.crop_width;
    u.storage_h = fh.crop_height;
  }
  frame_region_undos_.push_back(std::move(u));
  has_any_step_ = true;
  return true;
}

void UndoRecorder::NoteFrameDurationBeforeChange(const ParsedCodestream& parsed,
                                                 size_t frame_index) {
  if (frame_index >= parsed.frames.size()) return;
  for (const auto& d : frame_duration_undos_) {
    if (d.first == frame_index) return;  // keep the value before the first change
  }
  frame_duration_undos_.emplace_back(frame_index,
                                     parsed.frames[frame_index].frame.duration);
  has_any_step_ = true;
}

void UndoRecorder::NoteFrameNameBeforeChange(const ParsedCodestream& parsed,
                                             size_t frame_index) {
  if (frame_index >= parsed.frames.size()) return;
  const FrameHeader& fh = parsed.frames[frame_index].frame;
  FrameNameUndo u;
  u.frame_index = frame_index;
  u.old_name_utf8 = fh.name;
  frame_name_undos_.push_back(std::move(u));
  has_any_step_ = true;
}

namespace {

const char* FrameTypeSlugForUndo(uint32_t t) {
  switch (t) {
    case kFrameTypeLF:
      return "lf";
    case kFrameTypeReferenceOnly:
      return "ref_only";
    case kFrameTypeSkipProgressive:
      return "skip_prog";
    default:
      return "regular";
  }
}

}  // namespace

void UndoRecorder::NoteAdaptiveLfSmoothingChange(
    bool on, const std::vector<size_t>& changed, size_t eligible) {
  if (changed.empty()) return;
  lf_smoothing_frames_ = changed;
  lf_smoothing_on_ = on;
  lf_smoothing_uniform_ = changed.size() == eligible;
  has_any_step_ = true;
}

void UndoRecorder::NoteFrameTypeBeforeChange(const ParsedCodestream& parsed,
                                             size_t frame_index) {
  if (frame_index >= parsed.frames.size()) return;
  const FrameHeader& fh = parsed.frames[frame_index].frame;
  FrameTypeUndo u;
  u.frame_index = frame_index;
  u.old_type = fh.frame_type;
  u.old_is_last = fh.is_last;
  u.old_save_before_ct = fh.save_before_ct;
  u.old_blend_mode = fh.blending_info.mode;
  u.old_blend_source = fh.blending_info.source;
  u.old_alpha_channel = fh.blending_info.alpha_channel;
  u.old_clamp = fh.blending_info.clamp;
  u.old_duration = fh.duration;
  u.old_have_crop = fh.have_crop;
  u.old_x0 = UnpackSigned(fh.ux0);
  u.old_y0 = UnpackSigned(fh.uy0);
  frame_type_undos_.push_back(u);
  has_any_step_ = true;
}

void UndoRecorder::NoteSplinesAddedOnFrames(
    const std::vector<std::pair<size_t, int64_t>>& entries) {
  if (entries.empty()) return;
  for (const auto& pr : entries) {
    SplineAddUndoEntry e;
    e.frame_index = pr.first;
    e.forward_body_delta_bits = pr.second;
    e.lf_chunk0_tail_trim_bytes = 0;
    spline_add_undos_.push_back(e);
  }
  has_any_step_ = true;
}

void UndoRecorder::NoteSplineBitsReplaced(const ParsedCodestream& parsed,
                                          const uint8_t* orig, size_t orig_size,
                                          size_t frame_index) {
  if (frame_index >= parsed.frames.size()) return;
  const FramedUnit& fu = parsed.frames[frame_index];
  const size_t a = fu.lf_global_spline_region_abs_start_bit;
  const size_t b = fu.lf_global_spline_region_abs_end_bit;
  if (b < a || (b + 7) / 8 > orig_size) {
    SetCodestreamNotReversible("spline span outside the input codestream");
    return;
  }
  for (const SplineBitsUndoEntry& e : spline_bits_undos_) {
    if (e.frame_index == frame_index) return;
  }
  SplineBitsUndoEntry e;
  e.frame_index = frame_index;
  e.old_bits = b - a;
  e.old_bytes.assign((e.old_bits + 7) / 8, 0);
  for (size_t i = 0; i < e.old_bits; ++i) {
    const size_t p = a + i;
    if ((orig[p >> 3] >> (p & 7)) & 1) {
      e.old_bytes[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
    }
  }
  e.forward_body_delta_bits = fu.spline_edit_delta_bits;
  spline_bits_undos_.push_back(std::move(e));
  has_any_step_ = true;
}

void UndoRecorder::FinalizeSplineLfGlobalChunk0TailTrim(
    const uint8_t* ref_cs, size_t ref_n, const uint8_t* out_cs, size_t out_n) {
  if (spline_add_undos_.empty() && spline_bits_undos_.empty() &&
      lf_global_scale_undos_.empty()) {
    return;
  }
  ParsedCodestream ref_parsed;
  ParsedCodestream out_parsed;
  if (!ReadCodestream(ref_cs, ref_n, &ref_parsed) ||
      !ReadCodestream(out_cs, out_n, &out_parsed)) {
    return;
  }
  std::vector<size_t> frames;
  for (const SplineAddUndoEntry& e : spline_add_undos_) {
    frames.push_back(e.frame_index);
  }
  for (const SplineBitsUndoEntry& e : spline_bits_undos_) {
    frames.push_back(e.frame_index);
  }
  for (const LfGlobalScaleUndoEntry& e : lf_global_scale_undos_) {
    frames.push_back(e.frame_index);
  }
  std::sort(frames.begin(), frames.end());
  frames.erase(std::unique(frames.begin(), frames.end()), frames.end());
  std::map<size_t, uint8_t> trim;
  for (size_t fi : frames) {
    trim[fi] = ComputeLfGlobalChunk0TailPaddingTrimBytes(
        out_cs, out_n, out_parsed, ref_cs, ref_n, ref_parsed, fi);
  }
  // Inserting splines grows LF-global section 0 by forward_body_delta_bits:
  // the N bits of the new spline bundle plus zero padding up to whole bytes.
  // Removing the bundle keeps that padding, so the undo trims
  // ceil((delta - N) / 8) bytes. (Comparing the forward output with the input
  // cannot find this: the splines are still in it.) Other LF-global edits on
  // the same pass (photon noise) insert and remove whole bytes.
  for (const SplineAddUndoEntry& e : spline_add_undos_) {
    const size_t fi = e.frame_index;
    if (fi >= out_parsed.frames.size()) continue;
    const FramedUnit& fu = out_parsed.frames[fi];
    if (fu.lf_global_spline_rel_end_bit < fu.lf_global_spline_rel_start_bit) {
      continue;
    }
    const int64_t n = static_cast<int64_t>(fu.lf_global_spline_rel_end_bit -
                                           fu.lf_global_spline_rel_start_bit);
    const int64_t pad = e.forward_body_delta_bits - n;
    trim[fi] = (pad > 0 && pad <= 255 * 8)
                   ? static_cast<uint8_t>((pad + 7) / 8)
                   : 0;
  }
  // Replacing O spline bits by N grows section 0 by the forward delta
  // D >= N - O (whole bytes); restoring O bits adds the same rounding again,
  // so the undo trims ceil((D - (N - O)) / 8) bytes.
  for (const SplineBitsUndoEntry& e : spline_bits_undos_) {
    const size_t fi = e.frame_index;
    if (fi >= out_parsed.frames.size()) continue;
    const FramedUnit& fu = out_parsed.frames[fi];
    if (fu.lf_global_spline_rel_end_bit < fu.lf_global_spline_rel_start_bit) {
      continue;
    }
    const int64_t n = static_cast<int64_t>(fu.lf_global_spline_rel_end_bit -
                                           fu.lf_global_spline_rel_start_bit);
    const int64_t pad =
        e.forward_body_delta_bits - (n - static_cast<int64_t>(e.old_bits));
    trim[fi] = (pad > 0 && pad <= 255 * 8)
                   ? static_cast<uint8_t>((pad + 7) / 8)
                   : 0;
  }
  for (SplineBitsUndoEntry& e : spline_bits_undos_) {
    auto it = trim.find(e.frame_index);
    if (it != trim.end()) {
      e.lf_chunk0_tail_trim_bytes = it->second;
    }
  }
  for (SplineAddUndoEntry& e : spline_add_undos_) {
    auto it = trim.find(e.frame_index);
    if (it != trim.end()) {
      e.lf_chunk0_tail_trim_bytes = it->second;
    }
  }
  for (LfGlobalScaleUndoEntry& e : lf_global_scale_undos_) {
    auto it = trim.find(e.frame_index);
    if (it != trim.end()) {
      e.lf_chunk0_tail_trim_bytes = it->second;
    }
  }
}

void UndoRecorder::NoteQuantRegionBefore(const ParsedCodestream& cs) {
  if (quant_region_noted_) return;
  quant_region_noted_ = true;
  for (size_t fi = 0; fi < cs.frames.size(); ++fi) {
    const FramedUnit& fu = cs.frames[fi];
    if (fu.frame.encoding != kFrameEncVarDCT) continue;
    if (cs.image.metadata.xyb_encoded) {
      qm_before_.emplace_back(fi, QmScaleSpecOf(fu.frame));
    }
    if (fu.lf_global_chan_corr_parsed) {
      chan_corr_before_.emplace_back(fi,
                                     LfChanCorrSpecOf(fu.lf_global_chan_corr));
    }
  }
}

void UndoRecorder::FinalizeQuantRegionUndo(const ParsedCodestream& cs) {
  qm_undos_.clear();
  chan_corr_undos_.clear();
  quant_region_pads_.clear();
  for (const auto& pr : qm_before_) {
    if (pr.first >= cs.frames.size()) continue;
    if (QmScaleSpecOf(cs.frames[pr.first].frame) != pr.second) {
      qm_undos_.push_back(pr);
    }
  }
  for (const auto& pr : chan_corr_before_) {
    if (pr.first >= cs.frames.size()) continue;
    if (LfChanCorrSpecOf(cs.frames[pr.first].lf_global_chan_corr) !=
        pr.second) {
      chan_corr_undos_.push_back(pr);
    }
  }
  for (size_t fi = 0; fi < cs.frames.size(); ++fi) {
    const FramedUnit& fu = cs.frames[fi];
    if (fu.lf_global_quantizer_edit && fu.lf_global_quantizer_tail_pad_bits) {
      quant_region_pads_.emplace_back(fi, fu.lf_global_quantizer_tail_pad_bits);
    }
  }
  if (!qm_undos_.empty() || !chan_corr_undos_.empty()) has_any_step_ = true;
}

void UndoRecorder::CaptureLfGlobalScaleBeforeApply(
    const ParsedCodestream& cs, const std::vector<size_t>* only_frames,
    uint32_t forward_new_scale) {
  lf_global_scale_undos_.clear();
  const auto want = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };
  std::optional<uint32_t> common_old;
  for (size_t fi = 0; fi < cs.frames.size(); ++fi) {
    if (!want(fi)) continue;
    const FramedUnit& fu = cs.frames[fi];
    const FrameHeader& fh = fu.frame;
    const uint32_t ft = fh.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) continue;
    if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) continue;
    if (fh.encoding == kFrameEncModular) continue;
    if (!fu.lf_global_quantizer_parsed) continue;
    if (forward_new_scale == fu.lf_global_quantizer_global_scale) continue;
    LfGlobalScaleUndoEntry e;
    e.frame_index = fi;
    e.old_scale = fu.lf_global_quantizer_global_scale;
    if (common_old.has_value() && *common_old != e.old_scale) {
      SetCodestreamNotReversible(
          "--lf-global-scale: edited frames had different prior global_scale "
          "(undo not emitted)");
      lf_global_scale_undos_.clear();
      return;
    }
    common_old = e.old_scale;
    lf_global_scale_undos_.push_back(std::move(e));
  }
  if (!lf_global_scale_undos_.empty()) {
    has_any_step_ = true;
  }
}

void UndoRecorder::CapturePhotonNoiseBeforeApply(
    const ParsedCodestream& cs, const std::vector<size_t>* only_frames) {
  photon_before_by_frame_.clear();
  photon_before_by_frame_.resize(cs.frames.size());
  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };
  for (size_t fi = 0; fi < cs.frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    const FramedUnit& fu = cs.frames[fi];
    const FrameHeader& fh = fu.frame;
    const uint32_t ft = fh.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) continue;
    if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) continue;
    size_t sec0 = 0;
    if (!LogicalSection0BodyByteOffsetRu(fu, &sec0)) continue;
    if (fu.body_bit_length == 0) continue;
    PhotonBeforeSnap& s = photon_before_by_frame_[fi];
    s.had_noise = (fh.flags & kFrameFlagNoise) != 0;
    if (s.had_noise && fu.lf_global_noise_raw_valid) {
      s.raw_valid = true;
      s.raw_bytes = fu.lf_global_noise_raw_bytes;
    }
  }
}

void UndoRecorder::FinalizePhotonNoiseAfterApply(const ParsedCodestream& cs) {
  photon_undos_.clear();
  for (size_t fi = 0; fi < cs.frames.size(); ++fi) {
    const FramedUnit& fu = cs.frames[fi];
    if (!fu.photon_noise_edit) continue;
    PhotonNoiseUndoSpec u;
    u.frame_index = fi;
    if (fi >= photon_before_by_frame_.size()) {
      SetCodestreamNotReversible("photon noise: internal undo snapshot mismatch");
      return;
    }
    const PhotonBeforeSnap& snap = photon_before_by_frame_[fi];
    if (fu.photon_noise_delta_bytes == 10) {
      u.forward_kind = PhotonNoiseForwardKind::kInsert;
    } else if (fu.photon_noise_delta_bytes == -10) {
      u.forward_kind = PhotonNoiseForwardKind::kRemove;
      if (!snap.had_noise || !snap.raw_valid) {
        SetCodestreamNotReversible(
            "photon noise: internal undo state for removed LUT");
        return;
      }
      u.prior_bytes = snap.raw_bytes;
    } else if (fu.photon_noise_delta_bytes == 0) {
      u.forward_kind = PhotonNoiseForwardKind::kReplace;
      if (!snap.had_noise || !snap.raw_valid) {
        SetCodestreamNotReversible(
            "photon noise: internal undo state for replaced LUT");
        return;
      }
      u.prior_bytes = snap.raw_bytes;
    } else {
      SetCodestreamNotReversible("photon noise: unknown splice delta for undo");
      return;
    }
    photon_undos_.push_back(u);
  }
  photon_before_by_frame_.clear();
  if (!photon_undos_.empty()) {
    has_any_step_ = true;
  }
}

void UndoRecorder::NoteLfDcQuantBefore(const ParsedCodestream& cs,
                                       const std::vector<size_t>& frames) {
  for (size_t fi : frames) {
    if (fi >= cs.frames.size()) continue;
    bool seen = false;
    for (const auto& pr : lf_dc_quant_before_) {
      if (pr.first == fi) seen = true;
    }
    if (seen) continue;
    lf_dc_quant_before_.emplace_back(fi, LfDcQuantSpecOf(cs.frames[fi]));
  }
}

void UndoRecorder::FinalizeLfDcQuantUndo(const ParsedCodestream& cs) {
  lf_dc_quant_undos_.clear();
  for (const auto& pr : lf_dc_quant_before_) {
    if (pr.first >= cs.frames.size()) continue;
    if (LfDcQuantSpecOf(cs.frames[pr.first]) == pr.second) continue;
    lf_dc_quant_undos_.push_back(pr);
  }
  std::sort(lf_dc_quant_undos_.begin(), lf_dc_quant_undos_.end());
  if (!lf_dc_quant_undos_.empty()) has_any_step_ = true;
}

void UndoRecorder::NoteFrameBlendBeforeOverrides(
    const ParsedCodestream& parsed,
    const std::vector<FrameBlendOverride>& overrides) {
  if (overrides.empty()) return;
  std::vector<bool> seen(parsed.frames.size(), false);
  const uint32_t num_extra = parsed.image.metadata.num_extra;
  for (const FrameBlendOverride& o : overrides) {
    if (o.frame_index >= parsed.frames.size()) continue;
    if (seen[o.frame_index]) continue;
    seen[o.frame_index] = true;
    const FrameHeader& fh = parsed.frames[o.frame_index].frame;
    BlendUndo u;
    u.frame_index = o.frame_index;
    u.num_extra = num_extra;
    u.is_last = fh.is_last;
    u.main = fh.blending_info;
    u.ec = fh.ec_blending_info;
    u.save_as_reference = fh.save_as_reference;
    blend_undos_.push_back(std::move(u));
    has_any_step_ = true;
  }
}

void UndoRecorder::NoteKeepReorder(KeepReorderUndoSpec spec,
                                   uint32_t num_extra) {
  if (spec.forward_order.empty()) return;
  keep_reorder_undo_ = true;
  keep_reorder_spec_ = std::move(spec);
  keep_reorder_num_extra_ = num_extra;
  has_any_step_ = true;
}

void UndoRecorder::NoteHiddenBlendSources(
    const std::vector<FrameHeader>& before, uint32_t before_w,
    uint32_t before_h, const ParsedCodestream& after) {
  const uint32_t aw = after.image.size.width;
  const uint32_t ah = after.image.size.height;
  const uint32_t num_extra = after.image.metadata.num_extra;
  for (size_t j = 0; j < after.frames.size(); ++j) {
    size_t i = j;
    if (keep_reorder_undo_) {
      if (j >= keep_reorder_spec_.forward_order.size()) continue;
      i = keep_reorder_spec_.forward_order[j];
    }
    if (i >= before.size()) continue;
    const FrameHeader& b = before[i];
    const FrameHeader& a = after.frames[j].frame;
    if (b.frame_type != a.frame_type ||
        (b.frame_type != kFrameTypeRegular &&
         b.frame_type != kFrameTypeSkipProgressive)) {
      continue;
    }
    if (!FrameNeedsBlendingSourceField(b, before_w, before_h) ||
        FrameNeedsBlendingSourceField(a, aw, ah)) {
      continue;
    }
    bool any_source = b.blending_info.source != 0;
    for (const FrameBlendingInfo& e : b.ec_blending_info) {
      if (e.source != 0) any_source = true;
    }
    if (!any_source) continue;
    bool have = false;
    for (const BlendUndo& u : blend_undos_) {
      if (u.frame_index == j) have = true;
    }
    if (have) continue;
    BlendUndo u;
    u.frame_index = j;
    u.num_extra = num_extra;
    u.is_last = b.is_last;
    u.main = b.blending_info;
    u.ec = b.ec_blending_info;
    u.save_as_reference = b.save_as_reference;
    blend_undos_.push_back(std::move(u));
    has_any_step_ = true;
  }
}

void UndoRecorder::NoteHeaderChanges(bool set_abs_orient_nonzero,
                                     bool set_rel_nonzero, uint32_t orient_after,
                                     bool set_main_bit_depth_nonzero,
                                     bool set_loops, bool set_tps,
                                     bool set_intensity_target) {
  if (set_abs_orient_nonzero || set_rel_nonzero) {
    orient_after_ = orient_after;
    if (orient_after != orient_before_) {
      undo_orientation_ = true;
      has_any_step_ = true;
    }
  }
  if (set_main_bit_depth_nonzero) {
    undo_main_bit_depth_ = true;
    has_any_step_ = true;
  }
  if (set_loops) {
    undo_loops_ = true;
    has_any_step_ = true;
  }
  if (set_tps) {
    undo_tps_ = true;
    has_any_step_ = true;
  }
  if (set_intensity_target) {
    undo_intensity_ = true;
    has_any_step_ = true;
  }
}

void UndoRecorder::SetSelectiveFramesCopy(const std::vector<size_t>& indices) {
  selective_frames_ = indices;
}

void UndoRecorder::FinalizePipelineCompatibility() {
  if (crop_undo_ && !frame_region_undos_.empty()) {
    SetCodestreamNotReversible(
        "--crop combined with --set-frame-region (multi-pass undo not emitted)");
  }
  if (!frame_region_undos_.empty() &&
      (!spline_add_undos_.empty() || !spline_bits_undos_.empty())) {
    SetCodestreamNotReversible(
        "--set-frame-region combined with a spline edit");
  }
}

void UndoRecorder::CaptureTocBeforeGroupOrder(
    const ParsedCodestream& cs, const std::vector<size_t>* only_frames,
    const uint8_t* orig, size_t orig_size) {
  if (!CaptureTocSnapshotsBeforeGroupOrder(cs, only_frames, &toc_snaps_)) {
    toc_snaps_.clear();
    return;
  }
  for (FramedUnitTocSnapshot& snap : toc_snaps_) {
    const FramedUnit& fu = cs.frames[snap.frame_index];
    if (snap.toc_perm.empty() || fu.toc_perm != fu.toc_perm_parsed) continue;
    const size_t a = fu.original_frame_byte_offset * 8 + fu.toc_start_bit;
    const size_t nb = fu.toc_perm_end_bits;
    if (nb < 2 || (a + nb + 7) / 8 > orig_size) continue;
    snap.toc_perm_nbits = nb;
    snap.toc_perm_bits.assign((nb + 7) / 8, 0);
    for (size_t i = 0; i < nb; ++i) {
      const size_t p = a + i;
      if ((orig[p >> 3] >> (p & 7)) & 1) {
        snap.toc_perm_bits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
      }
    }
  }
}

void UndoRecorder::FinalizeTocGroupOrderAfterApply(bool toc_changed) {
  if (!toc_changed) {
    toc_snaps_.clear();
    return;
  }
  toc_undo_ = true;
  has_any_step_ = true;
}

bool UndoRecorder::BuildUndoCommandLine(const char* argv0, const char* out_jxl,
                                        const char* restored_jxl,
                                        std::string* out_line) const {
  out_line->clear();
  if (!box_pipeline_ok_ || !codestream_ok_ || !has_any_step_) return false;
  // An arbitrary TOC permutation has no argv inverse, but no permutation at all
  // (the usual case) comes back with --group_order=0.
  bool toc_was_canonical = true;
  for (const FramedUnitTocSnapshot& snap : toc_snaps_) {
    if (!snap.toc_perm.empty() || snap.toc_strip_perm_reorder) {
      toc_was_canonical = false;
    }
  }
  if (toc_undo_ && !toc_was_canonical) {
    for (const FramedUnitTocSnapshot& snap : toc_snaps_) {
      if (snap.toc_strip_perm_reorder ||
          (!snap.toc_perm.empty() && snap.toc_perm_nbits == 0)) {
        return FailUndo(
            "--group_order on a frame whose TOC permutation bits could not be "
            "captured");
      }
    }
  }
  if (!lf_smoothing_frames_.empty() && !lf_smoothing_uniform_) {
    // Frames in scope started out mixed; one --set-lf-smoothing cannot put
    // them back individually.
    return FailUndo("--set-lf-smoothing: the frames in scope started out "
                    "mixed; one option cannot restore them individually");
  }
  // Blend undos use frame indices of OUTPUT, which the undo's own keep list
  // remaps. With a reorder, a frame whose tail the undo reorder would not
  // restore (or that --set-frame-blends touched) gets its original blending
  // and target back; only first copies of repeated frames survive the undo.
  std::vector<BlendUndo> blend_undos = blend_undos_;
  if (keep_reorder_undo_) {
    const KeepReorderUndoSpec& ks = keep_reorder_spec_;
    const size_t n_src = ks.headers_before.size();
    std::vector<size_t> first_pos(n_src, static_cast<size_t>(-1));
    for (size_t j = 0; j < ks.forward_order.size(); ++j) {
      if (first_pos[ks.forward_order[j]] == static_cast<size_t>(-1)) {
        first_pos[ks.forward_order[j]] = j;
      }
    }
    std::vector<uint8_t> want(n_src, 0);
    for (size_t i = 0; i < n_src; ++i) want[i] = ks.tail_fix[i];
    for (const BlendUndo& b : blend_undos_) {
      if (b.frame_index < ks.forward_order.size()) {
        want[ks.forward_order[b.frame_index]] = 1;
      }
    }
    blend_undos.clear();
    for (size_t i = 0; i < n_src; ++i) {
      if (!want[i]) continue;
      const FrameHeader& fh = ks.headers_before[i];
      if (fh.frame_type != kFrameTypeRegular &&
          fh.frame_type != kFrameTypeSkipProgressive) {
        return FailUndo("--keep-listed-frames: a frame whose blending the undo "
                        "must restore is not regular");
      }
      BlendUndo u;
      u.frame_index = first_pos[i];
      u.num_extra = keep_reorder_num_extra_;
      u.is_last = fh.is_last;
      u.main = fh.blending_info;
      u.ec = fh.ec_blending_info;
      u.save_as_reference = fh.save_as_reference;
      blend_undos.push_back(std::move(u));
    }
  }
  for (const BlendUndo& b : blend_undos) {
    if (!ExtraChannelBlendingMatchesMain(b.main, b.ec)) {
      return FailUndo("extra channel blending differs from the main blending; "
                      "--set-frame-blends cannot restore it");
    }
  }
  // Frame indices for the undo run. Edits before the keep step address its
  // input (this run's output), where source frame i first sits at
  // first_pos[i]; frame names, applied after the keep step, address its output
  // (this run's input).
  std::vector<size_t> keep_first_pos;
  if (keep_reorder_undo_) {
    const KeepReorderUndoSpec& ks = keep_reorder_spec_;
    keep_first_pos.assign(ks.headers_before.size(), static_cast<size_t>(-1));
    for (size_t j = 0; j < ks.forward_order.size(); ++j) {
      if (keep_first_pos[ks.forward_order[j]] == static_cast<size_t>(-1)) {
        keep_first_pos[ks.forward_order[j]] = j;
      }
    }
  }
  auto pre = [&](size_t i) {
    return (keep_reorder_undo_ && i < keep_first_pos.size()) ? keep_first_pos[i]
                                                              : i;
  };
  auto post = [&](size_t j) {
    const std::vector<size_t>& fw = keep_reorder_spec_.forward_order;
    return (keep_reorder_undo_ && j < fw.size()) ? fw[j] : j;
  };
  std::string cmd;
  cmd += ShellQuotePath(argv0);
  cmd += ' ';
  cmd += ShellQuotePath(out_jxl);

  if (keep_reorder_undo_) {
    cmd += " --keep-listed-frames --keep-frames=";
    const std::vector<size_t>& fw = keep_reorder_spec_.forward_order;
    const size_t n = keep_reorder_spec_.headers_before.size();
    std::vector<size_t> inv(n, static_cast<size_t>(-1));
    for (size_t j = 0; j < fw.size(); ++j) {
      if (inv[fw[j]] == static_cast<size_t>(-1)) inv[fw[j]] = j;
    }
    for (size_t i = 0; i < n; ++i) {
      if (i != 0) cmd += ',';
      char b[32];
      snprintf(b, sizeof(b), "%" PRIuS, inv[i]);
      cmd += b;
    }
  }

  if (undo_orientation_) {
    char buf[64];
    snprintf(buf, sizeof(buf), " --set-orientation=%" PRIu32, orient_before_);
    cmd += buf;
  }
  if (undo_main_bit_depth_) {
    char buf[64];
    snprintf(buf, sizeof(buf), " --set-bits-per-sample=%" PRIu32,
             main_bit_depth_before_.bits_per_sample);
    cmd += buf;
    if (main_bit_depth_before_.float_sample) {
      cmd += " --set-main-float=1";
      char ebuf[48];
      snprintf(ebuf, sizeof(ebuf), " --set-main-exp=%" PRIu32,
               main_bit_depth_before_.exp_bits);
      cmd += ebuf;
    } else {
      cmd += " --set-main-float=0";
    }
  }
  if (undo_loops_ && have_animation_before_) {
    char buf[64];
    snprintf(buf, sizeof(buf), " --set-num-loops=%" PRIu32, num_loops_before_);
    cmd += buf;
  }
  if (undo_tps_ && have_animation_before_) {
    char buf[80];
    snprintf(buf, sizeof(buf), " --set-tps=%" PRIu32 "/%" PRIu32, tps_num_before_,
             tps_den_before_);
    cmd += buf;
  }

  if (undo_intensity_) {
    if (tone_mapping_before_.all_default) {
      cmd += " --set-intensity-target=default";
    } else if (!tone_mapping_before_.relative_to_max_display &&
               tone_mapping_before_.min_nits == FloatToF16Bits(0.f) &&
               tone_mapping_before_.linear_below == FloatToF16Bits(0.f)) {
      char buf[96];
      snprintf(buf, sizeof(buf), " --set-intensity-target=%.9g",
               static_cast<double>(
                   F16BitsToFloat(tone_mapping_before_.intensity_target)));
      cmd += buf;
    }
  }

  if (undo_extra_channels_) {
    for (const auto& pr : extra_channel_undo_) {
      if (!AppendSetExtraChannelRestoreToCmd(pr.first, pr.second, &cmd)) {
        return FailUndo("extra channel header restore cannot be expressed");
      }
    }
  }

  // Forward pass applies opsin before crop, then gab/epf/splines/photon, then
  // lf_dc, lf_global, toc, blend (jxltran.cc). VerifyRoundtripCodestream applies
  // inverses in reverse composition order on a ParsedCodestream; the emitted
  // reversible_undo argv still follows jxltran's fixed per-invocation order, so
  // a single manual run may not match Verify unless operations commute.
  if (!lf_global_scale_undos_.empty()) {
    std::vector<size_t> ord;
    ord.reserve(lf_global_scale_undos_.size());
    for (size_t i = 0; i < lf_global_scale_undos_.size(); ++i) {
      ord.push_back(i);
    }
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
      return lf_global_scale_undos_[a].frame_index <
             lf_global_scale_undos_[b].frame_index;
    });
    cmd += " --frames=";
    for (size_t k = 0; k < ord.size(); ++k) {
      if (k != 0) cmd += ',';
      char b[32];
      snprintf(b, sizeof(b), "%" PRIuS,
               pre(lf_global_scale_undos_[ord[k]].frame_index));
      cmd += b;
    }
    char gbuf[48];
    snprintf(gbuf, sizeof(gbuf), " --lf-global-scale=%" PRIu32,
             lf_global_scale_undos_[ord[0]].old_scale);
    cmd += gbuf;
  }
  const auto append_frame_specs =
      [&](const char* opt,
          const std::vector<std::pair<size_t, std::string>>& v) {
        if (v.empty()) return;
        cmd += opt;
        for (size_t i = 0; i < v.size(); ++i) {
          if (i != 0) cmd += ',';
          char b[32];
          snprintf(b, sizeof(b), "%" PRIuS ":", pre(v[i].first));
          cmd += b;
          cmd += v[i].second;
        }
      };
  append_frame_specs(" --set-qm-scale=", qm_undos_);
  append_frame_specs(" --set-lf-chan-corr=", chan_corr_undos_);
  if (!quant_region_pads_.empty()) {
    cmd += " --lf-global-unpad=";
    for (size_t i = 0; i < quant_region_pads_.size(); ++i) {
      if (i != 0) cmd += ',';
      char b[48];
      snprintf(b, sizeof(b), "%" PRIuS ":%u", pre(quant_region_pads_[i].first),
               static_cast<unsigned>(quant_region_pads_[i].second));
      cmd += b;
    }
  }
  if (!lf_global_scale_undos_.empty() && spline_add_undos_.empty() &&
      spline_bits_undos_.empty()) {
    bool any_trim_lf = false;
    std::map<size_t, uint8_t> trim_lf;
    for (const LfGlobalScaleUndoEntry& e : lf_global_scale_undos_) {
      if (e.lf_chunk0_tail_trim_bytes == 0) continue;
      any_trim_lf = true;
      trim_lf[pre(e.frame_index)] = e.lf_chunk0_tail_trim_bytes;
    }
    if (any_trim_lf) {
      cmd += " --lf-global-chunk0-tail-trim-bytes=";
      bool first_tp = true;
      for (const auto& pr : trim_lf) {
        if (!first_tp) cmd += ',';
        first_tp = false;
        char tbuf[48];
        snprintf(tbuf, sizeof(tbuf), "%" PRIuS ":%u", pr.first,
                 static_cast<unsigned>(pr.second));
        cmd += tbuf;
      }
    }
  }

  if (!lf_dc_quant_undos_.empty()) {
    cmd += " --set-lf-dc-quant=";
    for (size_t i = 0; i < lf_dc_quant_undos_.size(); ++i) {
      if (i != 0) cmd += ',';
      char b[32];
      snprintf(b, sizeof(b), "%" PRIuS ":", pre(lf_dc_quant_undos_[i].first));
      cmd += b;
      cmd += lf_dc_quant_undos_[i].second;
    }
  }

  for (size_t fri = 0; fri < frame_region_undos_.size(); ++fri) {
    const FrameRegionUndo& fr = frame_region_undos_[fri];
    int64_t dx = 0;
    int64_t dy = 0;
    uint64_t dw = 0;
    uint64_t dh = 0;
    StorageRectToDisplayAabb(orient_after_, fr.canvas_w, fr.canvas_h,
                             fr.old_storage_x, fr.old_storage_y, fr.storage_w,
                             fr.storage_h, &dx, &dy, &dw, &dh);
    cmd += " --set-frame-region=";
    char buf[160];
    snprintf(buf, sizeof(buf),
             "%" PRIuS ":%" PRIu64 "x%" PRIu64 "%+" PRId64 "%+" PRId64,
             pre(fr.frame_index), dw, dh, dx, dy);
    cmd += buf;
  }

  if (crop_undo_) {
    // The original canvas, placed on the cropped one, in the output's display
    // space (what --crop reads in the undo run).
    int64_t dx = 0;
    int64_t dy = 0;
    uint64_t dw = 0;
    uint64_t dh = 0;
    StorageRectToDisplayAabb(orient_after_, crop_new_w_, crop_new_h_,
                             -crop_storage_dx_, -crop_storage_dy_, crop_old_w_,
                             crop_old_h_, &dx, &dy, &dw, &dh);
    char buf[128];
    snprintf(buf, sizeof(buf),
             " --crop=%" PRIu64 "x%" PRIu64 "%+" PRId64 "%+" PRId64, dw, dh, dx,
             dy);
    cmd += buf;
  }

  if (opsin_undo_) {
    cmd += " --set-opsin=";
    cmd += opsin_restore_spec_;
  }

  if (toc_undo_ && !toc_was_canonical) {
    // Some frames had a permutation: restore each frame's TOC order exactly
    // (NBITS 0 = no permutation).
    static const char kHex[] = "0123456789abcdef";
    cmd += " --toc-permutation=";
    for (size_t i = 0; i < toc_snaps_.size(); ++i) {
      const FramedUnitTocSnapshot& snap = toc_snaps_[i];
      if (i != 0) cmd += ',';
      char b[48];
      snprintf(b, sizeof(b), "%" PRIuS ":%" PRIuS ":", pre(snap.frame_index),
               snap.toc_perm_nbits);
      cmd += b;
      for (uint8_t v : snap.toc_perm_bits) {
        cmd += kHex[v >> 4];
        cmd += kHex[v & 15];
      }
    }
  } else if (toc_undo_) {
    cmd += " --group_order=0";
    if (!selective_frames_.empty()) {
      cmd += " --frames=";
      for (size_t i = 0; i < selective_frames_.size(); ++i) {
        if (i != 0) cmd += ',';
        char b[32];
        snprintf(b, sizeof(b), "%" PRIuS, pre(selective_frames_[i]));
        cmd += b;
      }
    }
  }

  if (!loop_filter_undos_.empty()) {
    cmd += " --set-loop-filter=";
    // The uniform form only reaches regular frames; with a frame type change
    // on the same pass, some of them are still reference-only when it runs.
    if (loop_filter_undo_uniform_ && frame_type_undos_.empty()) {
      cmd += loop_filter_undos_[0].spec;
    } else {
      for (size_t i = 0; i < loop_filter_undos_.size(); ++i) {
        if (i != 0) cmd += ',';
        char b[32];
        snprintf(b, sizeof(b), "%" PRIuS ":",
                 pre(loop_filter_undos_[i].frame_index));
        cmd += b;
        cmd += loop_filter_undos_[i].spec;
      }
    }
  }

  if (!frame_duration_undos_.empty()) {
    cmd += " --set-frame-durations=";
    for (size_t i = 0; i < frame_duration_undos_.size(); ++i) {
      char b[48];
      snprintf(b, sizeof(b), "%s%" PRIuS ":%" PRIu32, i ? "," : "",
               frame_duration_undos_[i].first, frame_duration_undos_[i].second);
      cmd += b;
    }
  }

  if (!frame_name_undos_.empty()) {
    cmd += " --set-frame-names=";
    for (ssize_t i = static_cast<ssize_t>(frame_name_undos_.size()) - 1; i >= 0;
         --i) {
      const FrameNameUndo& fn = frame_name_undos_[static_cast<size_t>(i)];
      if (i != static_cast<ssize_t>(frame_name_undos_.size()) - 1) {
        cmd += ',';
      }
      char idxbuf[32];
      snprintf(idxbuf, sizeof(idxbuf), "%" PRIuS ":", post(fn.frame_index));
      cmd += idxbuf;
      AppendFrameNameTokenForUndo(&cmd, fn.old_name_utf8);
    }
  }

  if (!lf_smoothing_frames_.empty()) {
    cmd += lf_smoothing_on_ ? " --set-lf-smoothing=off" : " --set-lf-smoothing=on";
    if (!selective_frames_.empty()) {
      cmd += " --frames=";
      for (size_t i = 0; i < selective_frames_.size(); ++i) {
        if (i != 0) cmd += ',';
        char b[32];
        snprintf(b, sizeof(b), "%" PRIuS, pre(selective_frames_[i]));
        cmd += b;
      }
    }
  }

  if (!frame_type_undos_.empty()) {
    cmd += " --set-frame-types=";
    for (ssize_t i = static_cast<ssize_t>(frame_type_undos_.size()) - 1; i >= 0;
         --i) {
      const FrameTypeUndo& ft = frame_type_undos_[static_cast<size_t>(i)];
      if (i != static_cast<ssize_t>(frame_type_undos_.size()) - 1) cmd += ',';
      char buf[256];
      snprintf(buf, sizeof(buf), "%" PRIuS ":%s", ft.frame_index,
               FrameTypeSlugForUndo(ft.old_type));
      cmd += buf;
      if (ft.old_type == kFrameTypeReferenceOnly) {
        // The only field a reference-only header carries that the other types
        // cannot always express.
        snprintf(buf, sizeof(buf), ":sbct=%d", ft.old_save_before_ct ? 1 : 0);
        cmd += buf;
      } else {
        snprintf(buf, sizeof(buf),
                 ":last=%d:blend=%u:src=%u:alpha=%u:clamp=%d:dur=%u",
                 ft.old_is_last ? 1 : 0, ft.old_blend_mode, ft.old_blend_source,
                 ft.old_alpha_channel, ft.old_clamp ? 1 : 0, ft.old_duration);
        cmd += buf;
        if (ft.old_have_crop) {
          snprintf(buf, sizeof(buf), ":x0=%d:y0=%d", ft.old_x0, ft.old_y0);
          cmd += buf;
        }
      }
    }
  }

  if (!blend_undos.empty()) {
    std::vector<size_t> ord(blend_undos.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
      return blend_undos[a].frame_index < blend_undos[b].frame_index;
    });
    cmd += " --set-frame-blends=";
    for (size_t k = 0; k < ord.size(); ++k) {
      const BlendUndo& b = blend_undos[ord[k]];
      if (k != 0) cmd += ',';
      char idxbuf[32];
      snprintf(idxbuf, sizeof(idxbuf), "%" PRIuS ":", b.frame_index);
      cmd += idxbuf;
      cmd += BlendModeSlug(b.main.mode);
      if (b.num_extra > 0) {
        char fbuf[160];
        snprintf(fbuf, sizeof(fbuf), ",alpha=%" PRIu32 ",clamp=%s,source=%" PRIu32,
                 b.main.alpha_channel, b.main.clamp ? "true" : "false",
                 b.main.source);
        cmd += fbuf;
      } else if (b.main.source != 0) {
        char fbuf[48];
        snprintf(fbuf, sizeof(fbuf), ",source=%" PRIu32, b.main.source);
        cmd += fbuf;
      }
      if (!b.is_last) {
        char tbuf[48];
        snprintf(tbuf, sizeof(tbuf), ",target=%" PRIu32,
                 b.save_as_reference & 3u);
        cmd += tbuf;
      }
    }
  }

  if (!spline_add_undos_.empty() || !spline_bits_undos_.empty()) {
    std::vector<size_t> u;
    u.reserve(spline_add_undos_.size());
    for (const SplineAddUndoEntry& e : spline_add_undos_) {
      u.push_back(pre(e.frame_index));
    }
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    if (!u.empty()) cmd += " --clear-splines-frames=";
    for (size_t i = 0; i < u.size(); ++i) {
      if (i != 0) cmd += ',';
      char buf[32];
      snprintf(buf, sizeof(buf), "%" PRIuS, u[i]);
      cmd += buf;
    }
    if (!spline_bits_undos_.empty()) {
      static const char kHex[] = "0123456789abcdef";
      cmd += " --set-spline-bits=";
      bool first_sb = true;
      for (const SplineBitsUndoEntry& e : spline_bits_undos_) {
        if (!first_sb) cmd += ',';
        first_sb = false;
        char buf[48];
        snprintf(buf, sizeof(buf), "%" PRIuS ":%" PRIuS ":", pre(e.frame_index),
                 e.old_bits);
        cmd += buf;
        for (uint8_t v : e.old_bytes) {
          cmd += kHex[v >> 4];
          cmd += kHex[v & 15];
        }
      }
    }
    bool any_trim = false;
    std::map<size_t, uint8_t> trim_by_frame;
    for (const SplineAddUndoEntry& e : spline_add_undos_) {
      if (e.lf_chunk0_tail_trim_bytes == 0) continue;
      any_trim = true;
      auto it = trim_by_frame.find(pre(e.frame_index));
      if (it != trim_by_frame.end() && it->second != e.lf_chunk0_tail_trim_bytes) {
        return FailUndo("different LF-global tail trims for one frame");
      }
      trim_by_frame[pre(e.frame_index)] = e.lf_chunk0_tail_trim_bytes;
    }
    for (const SplineBitsUndoEntry& e : spline_bits_undos_) {
      if (e.lf_chunk0_tail_trim_bytes == 0) continue;
      any_trim = true;
      auto it = trim_by_frame.find(pre(e.frame_index));
      if (it != trim_by_frame.end() && it->second != e.lf_chunk0_tail_trim_bytes) {
        return FailUndo("different LF-global tail trims for one frame");
      }
      trim_by_frame[pre(e.frame_index)] = e.lf_chunk0_tail_trim_bytes;
    }
    for (const LfGlobalScaleUndoEntry& e : lf_global_scale_undos_) {
      if (e.lf_chunk0_tail_trim_bytes == 0) continue;
      any_trim = true;
      auto it = trim_by_frame.find(pre(e.frame_index));
      if (it != trim_by_frame.end() && it->second != e.lf_chunk0_tail_trim_bytes) {
        return FailUndo("different LF-global tail trims for one frame");
      }
      trim_by_frame[pre(e.frame_index)] = e.lf_chunk0_tail_trim_bytes;
    }
    if (any_trim) {
      cmd += " --lf-global-chunk0-tail-trim-bytes=";
      bool first_tp = true;
      for (const auto& pr : trim_by_frame) {
        if (pr.second == 0) continue;
        if (!first_tp) {
          cmd += ',';
        }
        first_tp = false;
        char tbuf[48];
        snprintf(tbuf, sizeof(tbuf), "%" PRIuS ":%u", pr.first,
                 static_cast<unsigned>(pr.second));
        cmd += tbuf;
      }
    }
  }

  if (!photon_undos_.empty()) {
    std::vector<size_t> fidx;
    fidx.reserve(photon_undos_.size());
    for (const PhotonNoiseUndoSpec& u : photon_undos_) {
      fidx.push_back(pre(u.frame_index));
    }
    std::sort(fidx.begin(), fidx.end());
    fidx.erase(std::unique(fidx.begin(), fidx.end()), fidx.end());
    auto append_photon_frames = [&]() {
      cmd += " --frames=";
      for (size_t i = 0; i < fidx.size(); ++i) {
        if (i != 0) cmd += ',';
        char b[32];
        snprintf(b, sizeof(b), "%" PRIuS, fidx[i]);
        cmd += b;
      }
    };
    const bool all_insert_forward =
        std::all_of(photon_undos_.begin(), photon_undos_.end(),
                    [](const PhotonNoiseUndoSpec& u) {
                      return u.forward_kind == PhotonNoiseForwardKind::kInsert;
                    });
    if (all_insert_forward) {
      cmd += " --set-photon-noise-iso=0";
      append_photon_frames();
    } else {
      const PhotonNoiseForwardKind k0 = photon_undos_[0].forward_kind;
      if (k0 != PhotonNoiseForwardKind::kRemove &&
          k0 != PhotonNoiseForwardKind::kReplace) {
        return FailUndo(
            "photon noise undo: frames were changed in different ways");
      }
      for (const PhotonNoiseUndoSpec& u : photon_undos_) {
        if (u.forward_kind != k0)
          return FailUndo(
              "photon noise undo: frames were changed in different ways");
      }
      const std::array<uint8_t, 10>& ref = photon_undos_[0].prior_bytes;
      for (const PhotonNoiseUndoSpec& u : photon_undos_) {
        if (u.prior_bytes != ref)
          return FailUndo(
              "photon noise undo: frames were changed in different ways");
      }
      cmd += " --set-photon-noise-weights=";
      cmd += HexLowerPhoton10(ref);
      append_photon_frames();
    }
  }

  cmd += ' ';
  cmd += ShellQuotePath(restored_jxl);
  *out_line = std::move(cmd);
  return true;
}

void ListLfDcQuantMulTargetFrames(const ParsedCodestream& cs, const float mul[3],
                                  const std::vector<size_t>* only_frames,
                                  std::vector<size_t>* out_frames) {
  out_frames->clear();
  bool any_mul_change = false;
  for (int c = 0; c < 3; ++c) {
    if (std::fabs(mul[c] - 1.0f) > 1e-5f) any_mul_change = true;
  }
  if (!any_mul_change) return;
  const auto want_frame = [&](size_t idx) -> bool {
    if (only_frames == nullptr || only_frames->empty()) return true;
    return std::binary_search(only_frames->begin(), only_frames->end(), idx);
  };
  for (size_t fi = 0; fi < cs.frames.size(); ++fi) {
    if (!want_frame(fi)) continue;
    const FramedUnit& fu = cs.frames[fi];
    const FrameHeader& fh = fu.frame;
    const uint32_t ft = fh.frame_type;
    if (ft == kFrameTypeLF || ft == kFrameTypeReferenceOnly) continue;
    if (ft != kFrameTypeRegular && ft != kFrameTypeSkipProgressive) continue;
    if (!fu.lf_global_dc_quant_parsed) continue;
    if (fu.spline_edit) continue;
    if (fu.toc_strip_perm_reorder || !fu.toc_body_stream_shuffle.empty()) {
      continue;
    }
    const size_t old_len = fu.lf_global_dc_quant_rel_region_old_len_bits;
    if (old_len != 1 && old_len != 49) continue;
    out_frames->push_back(fi);
  }
}

bool ArgsBoxPipelineReversibleForUndo(bool strip_nonzero, bool jxlp_non_keep,
                                      bool box_order_non_keep, bool brob_non_keep,
                                      bool append_jxl, bool meta_set_any) {
  return !strip_nonzero && !jxlp_non_keep && !box_order_non_keep &&
         !brob_non_keep && !append_jxl && !meta_set_any;
}

}  // namespace jxltran
