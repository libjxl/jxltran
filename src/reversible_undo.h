// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#ifndef TOOLS_JXLTRAN_SRC_REVERSIBLE_UNDO_H_
#define TOOLS_JXLTRAN_SRC_REVERSIBLE_UNDO_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "frame_header.h"
#include "operations.h"
#include "toc_group_order.h"

namespace jxltran {

struct ParsedCodestream;
struct FrameBlendOverride;

enum class ReversibleCheckStatus {
  kNotReversibleSkipped,
  kOk,
  kMismatch,
};

// Collects inverse codestream steps for a single jxltran forward run.
// Box-level options that drop or rewrite non-codestream container bytes (strip,
// jxlp remux, box order, brob, append, metadata set) disable the undo line and
// skip --check_reversible; pure --container remux does not.
class UndoRecorder {
 public:
  void Reset();

  void SetBoxPipelineNotReversible(const char* reason);
  void SetCodestreamNotReversible(const char* reason);

  bool box_pipeline_reversible() const { return box_pipeline_ok_; }
  bool codestream_undo_supported() const { return codestream_ok_; }
  // False when the run changed nothing in the codestream.
  bool has_any_step() const { return has_any_step_; }
  const char* block_reason() const { return block_reason_; }
  // Why the last BuildUndoCommandLine returned false (nullptr if no reason).
  const char* undo_fail_reason() const { return undo_fail_reason_; }

  // --- Capture helpers (call from jxltran transform in forward order) ---

  void CapturePreHeader(const ParsedCodestream& parsed);
  void NoteHeaderChanges(bool set_abs_orient_nonzero, bool set_rel_nonzero,
                         uint32_t orient_after, bool set_main_bit_depth_nonzero,
                         bool set_loops, bool set_tps, bool set_intensity_target);
  void SetSelectiveFramesCopy(const std::vector<size_t>& indices);

  // Call immediately before ApplyHeaderMod when |patches| is non-empty; records
  // per-index ExtraChannelInfo snapshots from the pre-apply codestream.
  void NoteExtraChannelHeaderBeforeApply(
      const ParsedCodestream& pre,
      const std::vector<ExtraChannelHeaderPatch>& patches);

  void NoteCropApplied(uint32_t old_canvas_w, uint32_t old_canvas_h,
                       int32_t storage_dx, int32_t storage_dy,
                       uint32_t new_canvas_w, uint32_t new_canvas_h);
  // Snapshot every frame's loop filter bundle before --gab-*, --set-epf-* or
  // --set-loop-filter; Finalize then records an exact --set-loop-filter undo
  // for the frames whose bundle changed.
  void CaptureLoopFilterBefore(const ParsedCodestream& cs);
  void FinalizeLoopFilterUndo(const ParsedCodestream& cs);
  // Call after all LF dequant edits: keeps only frames whose bundle changed.
  void FinalizeLfDcQuantUndo(const ParsedCodestream& cs);
  // Opsin bundle (OpsinSpecOf) before / after the opsin edits of this run;
  // the undo restores |before| exactly with --set-opsin.
  void NoteOpsinRestore(const std::string& before, const std::string& after);

  // |orient_before_header| is the EXIF tag before --set-orientation in this
  // run (same basis as --crop / --set-frame-region).
  bool CaptureFrameRegionBeforeMove(const ParsedCodestream& parsed,
                                    size_t frame_index,
                                    uint32_t orient_before_header);
  void NoteFrameNameBeforeChange(const ParsedCodestream& parsed,
                                 size_t frame_index);
  void NoteFrameDurationBeforeChange(const ParsedCodestream& parsed,
                                     size_t frame_index);
  // |changed| = frames ApplyAdaptiveLfSmoothing flipped to |on|; |eligible| =
  // frames in scope that carry the flag.
  void NoteAdaptiveLfSmoothingChange(bool on, const std::vector<size_t>& changed,
                                     size_t eligible);
  // Records the header fields --set-frame-types would drop, so the undo can
  // pass them back. Call before ApplySetFrameTypes.
  void NoteFrameTypeBeforeChange(const ParsedCodestream& parsed,
                                 size_t frame_index);

  // |entries| lists (codestream frame index, forward |spline_edit_delta_bits|)
  // for each insert, in the same order as |ApplySplinesFromFile| applied blocks.
  void NoteSplinesAddedOnFrames(
      const std::vector<std::pair<size_t, int64_t>>& entries);

  // Call after --set-splines-from / --clear-splines-frames / --set-spline-bits
  // replaced or removed the existing splines of |frame_index| (|parsed| was
  // read from |orig|): records the original spline bits for the undo.
  void NoteSplineBitsReplaced(const ParsedCodestream& parsed,
                              const uint8_t* orig, size_t orig_size,
                              size_t frame_index);

  // After OUTPUT is written, compares LF-global physical chunk0 vs the
  // pre-transform codestream and fills per-entry tail trim counts (0–255)
  // for spline-add and --lf-global-scale undos.
  void FinalizeSplineLfGlobalChunk0TailTrim(const uint8_t* ref_codestream,
                                            size_t ref_size,
                                            const uint8_t* out_codestream,
                                            size_t out_size);

  // Call before --saturation / --set-qm-scale / --set-lf-chan-corr: records
  // each frame's qm scales and LfChannelCorrelation (first call wins).
  void NoteQuantRegionBefore(const ParsedCodestream& cs);
  // Call after all edits of the LF-global quantizer region (global_scale,
  // channel correlation) and qm scales: keeps the frames that changed and the
  // tail padding the forward edits appended (undone with --lf-global-unpad).
  void FinalizeQuantRegionUndo(const ParsedCodestream& cs);
  // Call immediately before ApplyLfGlobalScale when |file_out| is set.
  void CaptureLfGlobalScaleBeforeApply(const ParsedCodestream& cs,
                                       const std::vector<size_t>* only_frames,
                                       uint32_t forward_new_scale);
  void CapturePhotonNoiseBeforeApply(const ParsedCodestream& cs,
                                     const std::vector<size_t>* only_frames);
  // Call immediately after a successful photon pass.
  void FinalizePhotonNoiseAfterApply(const ParsedCodestream& cs);

  // Call before --lf-dc-quant-mul / --set-lf-dc-quant with the frames it may
  // touch (pre-apply |cs|); records each frame's original bundle (first call
  // per frame wins). Unchanged frames are dropped when building the undo.
  void NoteLfDcQuantBefore(const ParsedCodestream& cs,
                           const std::vector<size_t>& frames);

  // Captures blending fields for each frame mentioned in |overrides| (first
  // mention per frame index only), before |ApplyFrameBlendOverrides|.
  void NoteFrameBlendBeforeOverrides(
      const ParsedCodestream& parsed,
      const std::vector<FrameBlendOverride>& overrides);

  // Full bijective --keep-listed-frames reorder (every frame index kept once).
  void NoteKeepReorder(KeepReorderUndoSpec spec, uint32_t num_extra);
  // After all edits: a frame whose blend source was stored in |before| (on a
  // |before_w| x |before_h| canvas) but is no longer stored (e.g. a crop made
  // a partial kReplace frame cover the canvas) gets its blending restored by
  // the undo, since reading the output back loses the source slot.
  void NoteHiddenBlendSources(const std::vector<FrameHeader>& before,
                              uint32_t before_w, uint32_t before_h,
                              const ParsedCodestream& after);

  bool has_any_undo_step() const { return has_any_step_; }

  // argv0: program path as invoked; out_jxl / restored_jxl paths are shell-quoted.
  bool BuildUndoCommandLine(const char* argv0, const char* out_jxl,
                            const char* restored_jxl,
                            std::string* out_line) const;


  void FinalizePipelineCompatibility();

  // Snapshots TOC-bearing fields before ApplyTocGroupOrder; call
  // FinalizeTocGroupOrderAfterApply(toc_changed) immediately after.
  // |orig| is the codestream |cs| was read from (for verbatim permutation
  // bits).
  void CaptureTocBeforeGroupOrder(const ParsedCodestream& cs,
                                  const std::vector<size_t>* only_frames,
                                  const uint8_t* orig, size_t orig_size);
  void FinalizeTocGroupOrderAfterApply(bool toc_changed);

 private:
  bool box_pipeline_ok_ = true;
  bool codestream_ok_ = true;
  const char* block_reason_ = nullptr;
  mutable const char* undo_fail_reason_ = nullptr;
  bool FailUndo(const char* reason) const {
    undo_fail_reason_ = reason;
    return false;
  }

  bool has_any_step_ = false;

  bool toc_undo_ = false;
  std::vector<FramedUnitTocSnapshot> toc_snaps_;

  // Pre-header snapshot (defaults if absent in bitstream).
  uint32_t orient_before_ = 1;
  // Orientation tag of the output. Undo crops and frame regions are given in
  // display space, which for the undo run is this orientation.
  uint32_t orient_after_ = 1;
  BitDepth main_bit_depth_before_{};
  bool have_animation_before_ = false;
  uint32_t num_loops_before_ = 0;
  uint32_t tps_num_before_ = 1;
  uint32_t tps_den_before_ = 1;

  bool crop_undo_ = false;
  uint32_t crop_old_w_ = 0;
  uint32_t crop_old_h_ = 0;
  int32_t crop_storage_dx_ = 0;
  int32_t crop_storage_dy_ = 0;
  uint32_t crop_new_w_ = 0;
  uint32_t crop_new_h_ = 0;

  // Per frame: LoopFilterBundleSpec before the edits ("" = no loop filter).
  std::vector<std::string> loop_filter_before_;
  struct LoopFilterUndo {
    size_t frame_index = 0;
    std::string spec;
  };
  std::vector<LoopFilterUndo> loop_filter_undos_;
  // Every frame with a loop filter changed and they all started out the same,
  // so the undo needs no frame indices.
  bool loop_filter_undo_uniform_ = false;

  bool opsin_undo_ = false;
  std::string opsin_restore_spec_;

  struct FrameRegionUndo {
    size_t frame_index = 0;
    // Original frame rectangle on the storage canvas.
    uint32_t canvas_w = 0;
    uint32_t canvas_h = 0;
    int64_t old_storage_x = 0;
    int64_t old_storage_y = 0;
    uint64_t storage_w = 0;
    uint64_t storage_h = 0;
  };
  std::vector<FrameRegionUndo> frame_region_undos_;

  struct FrameNameUndo {
    size_t frame_index = 0;
    std::vector<uint8_t> old_name_utf8;
  };
  std::vector<FrameNameUndo> frame_name_undos_;
  // (frame index, duration before the first change), in first-seen order.
  std::vector<std::pair<size_t, uint32_t>> frame_duration_undos_;

  // Frames whose adaptive LF smoothing flag was flipped to |lf_smoothing_on_|.
  // The argv inverse covers every eligible frame in scope, so it is only exact
  // when all of them flipped (|lf_smoothing_uniform_|).
  std::vector<size_t> lf_smoothing_frames_;
  bool lf_smoothing_on_ = false;
  bool lf_smoothing_uniform_ = false;

  struct FrameTypeUndo {
    size_t frame_index = 0;
    uint32_t old_type = 0;
    bool old_is_last = false;
    bool old_save_before_ct = false;
    uint32_t old_blend_mode = 0;
    uint32_t old_blend_source = 0;
    uint32_t old_alpha_channel = 0;
    bool old_clamp = false;
    uint32_t old_duration = 0;
    bool old_have_crop = false;
    int32_t old_x0 = 0;
    int32_t old_y0 = 0;
  };
  std::vector<FrameTypeUndo> frame_type_undos_;

  bool undo_orientation_ = false;
  bool undo_main_bit_depth_ = false;
  bool undo_loops_ = false;
  bool undo_tps_ = false;
  bool undo_intensity_ = false;
  ToneMapping tone_mapping_before_{};
  bool image_metadata_all_default_before_ = false;

  bool undo_extra_channels_ = false;
  std::vector<std::pair<size_t, ExtraChannelInfo>> extra_channel_undo_;

  std::vector<size_t> selective_frames_;

  struct LfGlobalScaleUndoEntry {
    size_t frame_index = 0;
    uint32_t old_scale = 0;
    uint8_t lf_chunk0_tail_trim_bytes = 0;
  };
  std::vector<LfGlobalScaleUndoEntry> lf_global_scale_undos_;

  struct SplineAddUndoEntry {
    size_t frame_index = 0;
    int64_t forward_body_delta_bits = 0;
    uint8_t lf_chunk0_tail_trim_bytes = 0;
  };
  std::vector<SplineAddUndoEntry> spline_add_undos_;

  struct SplineBitsUndoEntry {
    size_t frame_index = 0;
    std::vector<uint8_t> old_bytes;
    size_t old_bits = 0;
    int64_t forward_body_delta_bits = 0;
    uint8_t lf_chunk0_tail_trim_bytes = 0;
  };
  std::vector<SplineBitsUndoEntry> spline_bits_undos_;

  struct PhotonBeforeSnap {
    bool had_noise = false;
    bool raw_valid = false;
    std::array<uint8_t, 10> raw_bytes{};
  };
  std::vector<PhotonBeforeSnap> photon_before_by_frame_;
  std::vector<PhotonNoiseUndoSpec> photon_undos_;

  // QmScaleSpecOf / LfChanCorrSpecOf per input frame before the edits, and
  // the frames that differ at write time.
  bool quant_region_noted_ = false;
  std::vector<std::pair<size_t, std::string>> qm_before_;
  std::vector<std::pair<size_t, std::string>> chan_corr_before_;
  std::vector<std::pair<size_t, std::string>> qm_undos_;
  std::vector<std::pair<size_t, std::string>> chan_corr_undos_;
  // (frame, zero bits appended to the LF-global chunk0 tail).
  std::vector<std::pair<size_t, uint8_t>> quant_region_pads_;

  // Original LF dequant bundle spec (LfDcQuantSpecOf) per input frame.
  std::vector<std::pair<size_t, std::string>> lf_dc_quant_before_;
  // Frames whose bundle differs at write time (set in FinalizeLfDcQuantUndo).
  std::vector<std::pair<size_t, std::string>> lf_dc_quant_undos_;

  struct BlendUndo {
    size_t frame_index = 0;
    uint32_t num_extra = 0;
    bool is_last = true;
    FrameBlendingInfo main{};
    std::vector<FrameBlendingInfo> ec;
    uint32_t save_as_reference = 0;
  };
  std::vector<BlendUndo> blend_undos_;

  bool keep_reorder_undo_ = false;
  KeepReorderUndoSpec keep_reorder_spec_;
  uint32_t keep_reorder_num_extra_ = 0;

  void BlockCs(const char* reason);
};

// True when box-level options do not drop or rewrite container bytes in a way
// that --check_reversible cannot validate from primary codestream equality alone.
// (--container no/yes/if-needed alone is OK: primary codestream bytes match.)
// --append-dummy-tail is excluded: it only extends the primary codestream before
// transforms, same as other codestream edits. --append-jxl is not: it merges
// arbitrary external codestream bytes.
bool ArgsBoxPipelineReversibleForUndo(bool strip_nonzero, bool jxlp_non_keep,
                                      bool box_order_non_keep, bool brob_non_keep,
                                      bool append_jxl, bool meta_set_any);

// Frames |ApplyLfDcQuantMul| would touch (call on pre-apply |cs|).
void ListLfDcQuantMulTargetFrames(const ParsedCodestream& cs, const float mul[3],
                                  const std::vector<size_t>* only_frames,
                                  std::vector<size_t>* out_frames);

}  // namespace jxltran

#endif  // TOOLS_JXLTRAN_SRC_REVERSIBLE_UNDO_H_
