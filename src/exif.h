// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Exif orientation tag in JXL "Exif" boxes, and keeping JPEG reconstruction
// data (jbrd) consistent with it.

#ifndef TOOLS_JXLTRAN_SRC_EXIF_H_
#define TOOLS_JXLTRAN_SRC_EXIF_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "box.h"

namespace jxltran {

// Reads the orientation tag (0x0112) from IFD0 of an Exif box payload (4-byte
// TIFF header offset, then TIFF). Returns false if the payload is not valid
// TIFF; |*present| tells whether IFD0 has the tag.
bool ExifGetOrientation(const std::vector<uint8_t>& payload, bool* present,
                        uint32_t* orientation);

// Sets the orientation tag in IFD0 to |orientation| (1..8).
// - Tag present: its value is overwritten in place (same size).
// - Tag missing, |orientation| 1: nothing to do (no tag means 1).
// - Tag missing otherwise: a copy of IFD0 with the tag added is appended at
//   the end and the TIFF header points to it; everything else (offsets, maker
//   notes) stays where it was. The payload grows.
// - Setting 1 on an IFD0 appended that way removes it again, restoring the
//   original bytes.
// |*changed| tells whether the payload changed. Returns false (payload
// untouched) on invalid TIFF or an orientation tag that is not one SHORT.
bool ExifSetOrientation(std::vector<uint8_t>* payload, uint32_t orientation,
                        bool* changed);

// Result of SyncJpegReconstructionOrientation.
enum class JpegExifSync {
  kNoJbrd,         // no jbrd box: nothing to keep consistent
  kUnchanged,      // Exif already said |orientation| (or no tag and 1)
  kUpdated,        // Exif (and jbrd if needed) updated
  kNoExif,         // jbrd present but no Exif box to update
  kNeedsBrotli,    // Exif is in a brob box and this build has no brotli
  kFailed,         // Exif or jbrd could not be parsed / updated
};

// For a recompressed JPEG (jbrd box present), sets the Exif orientation tag to
// |orientation| so the reconstructed JPEG matches the codestream header. A
// brob-wrapped Exif box is decompressed and recompressed with the settings
// that reproduce its original bytes (|*brob_bytes_exact| false if none did).
// When the Exif size changes, the Exif APP marker length in jbrd is updated.
JpegExifSync SyncJpegReconstructionOrientation(std::vector<JxlBox>* boxes,
                                               uint32_t orientation,
                                               bool* brob_bytes_exact);

// Orientation tag of the container's Exif box, for --info. Returns false if
// there is no readable Exif box (|*brob_unreadable| when it is brob-wrapped
// and this build has no brotli).
bool ContainerExifOrientation(const std::vector<JxlBox>& boxes, bool* present,
                              uint32_t* orientation, bool* brob_unreadable);

}  // namespace jxltran

#endif  // TOOLS_JXLTRAN_SRC_EXIF_H_
