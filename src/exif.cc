// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "exif.h"

#include <algorithm>
#include <cstring>

namespace jxltran {

namespace {

constexpr uint16_t kOrientationTag = 0x0112;
constexpr uint16_t kTypeShort = 3;

// TIFF block inside an Exif box payload.
struct Tiff {
  size_t start = 0;  // payload offset of the byte-order mark
  bool le = false;
  size_t ifd0 = 0;   // payload offset of IFD0
  uint16_t count = 0;
};

uint32_t Get(const std::vector<uint8_t>& p, size_t pos, int n, bool le) {
  uint32_t v = 0;
  for (int i = 0; i < n; ++i) {
    const uint32_t b = p[pos + (le ? n - 1 - i : i)];
    v = (v << 8) | b;
  }
  return v;
}

void Put(std::vector<uint8_t>* p, size_t pos, int n, bool le, uint32_t v) {
  for (int i = 0; i < n; ++i) {
    const uint8_t b = static_cast<uint8_t>(v >> (8 * (n - 1 - i)));
    (*p)[pos + (le ? n - 1 - i : i)] = b;
  }
}

bool ParseTiff(const std::vector<uint8_t>& p, Tiff* t) {
  if (p.size() < 4) return false;
  const uint64_t off = Get(p, 0, 4, false);
  if (off > p.size() || 4 + off + 8 > p.size()) return false;
  t->start = 4 + static_cast<size_t>(off);
  if (p[t->start] == 'I' && p[t->start + 1] == 'I') {
    t->le = true;
  } else if (p[t->start] == 'M' && p[t->start + 1] == 'M') {
    t->le = false;
  } else {
    return false;
  }
  if (Get(p, t->start + 2, 2, t->le) != 42) return false;
  const uint64_t ifd0 = t->start + uint64_t{Get(p, t->start + 4, 4, t->le)};
  if (ifd0 + 2 > p.size()) return false;
  t->ifd0 = static_cast<size_t>(ifd0);
  t->count = static_cast<uint16_t>(Get(p, t->ifd0, 2, t->le));
  // Entries plus the next-IFD pointer.
  if (t->ifd0 + 2 + size_t{12} * t->count + 4 > p.size()) return false;
  return true;
}

size_t EntryPos(const Tiff& t, size_t i) { return t.ifd0 + 2 + 12 * i; }

// Index of the orientation entry, or t.count if absent.
size_t FindOrientation(const std::vector<uint8_t>& p, const Tiff& t) {
  for (size_t i = 0; i < t.count; ++i) {
    if (Get(p, EntryPos(t, i), 2, t.le) == kOrientationTag) return i;
  }
  return t.count;
}

// IFD bytes (count, entries, next pointer) with entry |skip| left out.
std::vector<uint8_t> IfdWithout(const std::vector<uint8_t>& p, const Tiff& t,
                                size_t skip) {
  std::vector<uint8_t> out(2);
  Put(&out, 0, 2, t.le, t.count - 1u);
  for (size_t i = 0; i < t.count; ++i) {
    if (i == skip) continue;
    const size_t e = EntryPos(t, i);
    out.insert(out.end(), p.begin() + e, p.begin() + e + 12);
  }
  const size_t next = EntryPos(t, t.count);
  out.insert(out.end(), p.begin() + next, p.begin() + next + 4);
  return out;
}

bool BitAt(const std::vector<uint8_t>& d, size_t bit) {
  return (d[bit >> 3] >> (bit & 7)) & 1;
}

// Reads |n| bits LSB first (JPEG XL bit order) at |*pos|.
bool ReadBits(const std::vector<uint8_t>& d, size_t* pos, int n,
              uint32_t* v) {
  if (*pos + n > d.size() * 8) return false;
  *v = 0;
  for (int i = 0; i < n; ++i) {
    *v |= static_cast<uint32_t>(BitAt(d, *pos + i)) << i;
  }
  *pos += n;
  return true;
}

void WriteBitsAt(std::vector<uint8_t>* d, size_t pos, int n, uint32_t v) {
  for (int i = 0; i < n; ++i) {
    const size_t bit = pos + i;
    const uint8_t mask = static_cast<uint8_t>(1u << (bit & 7));
    if ((v >> i) & 1) {
      (*d)[bit >> 3] |= mask;
    } else {
      (*d)[bit >> 3] &= static_cast<uint8_t>(~mask);
    }
  }
}

// Bit position of the 16-bit length of the first Exif APP marker in a jbrd
// box (libjxl JPEGData::VisitFields: is_gray, marker list, then per APP
// marker its type and length). Returns false if jbrd has no Exif marker or
// cannot be parsed.
bool FindJbrdExifLength(const std::vector<uint8_t>& jbrd, size_t* len_pos,
                        uint32_t* len) {
  size_t pos = 0;
  uint32_t v = 0;
  if (!ReadBits(jbrd, &pos, 1, &v)) return false;  // is_gray
  size_t num_app = 0;
  for (size_t n = 0;; ++n) {
    if (n > 16384 || !ReadBits(jbrd, &pos, 6, &v)) return false;
    const uint32_t marker = v + 0xc0;
    if ((marker & 0xf0) == 0xe0) ++num_app;
    if (marker == 0xd9) break;
  }
  for (size_t i = 0; i < num_app; ++i) {
    uint32_t sel = 0;
    uint32_t type = 0;
    if (!ReadBits(jbrd, &pos, 2, &sel)) return false;
    if (sel == 0) {
      type = 0;
    } else if (sel == 1) {
      type = 1;
    } else if (sel == 2) {
      if (!ReadBits(jbrd, &pos, 1, &type)) return false;
      type += 2;
    } else {
      if (!ReadBits(jbrd, &pos, 2, &type)) return false;
      type += 4;
    }
    const size_t here = pos;
    if (!ReadBits(jbrd, &pos, 16, &v)) return false;
    if (type == 2) {  // AppMarkerType::kExif
      *len_pos = here;
      *len = v;
      return true;
    }
  }
  return false;
}

bool IsType(const JxlBox& b, const char* t) {
  return memcmp(b.type, t, 4) == 0;
}

bool IsBrobOf(const JxlBox& b, const char* t) {
  return IsType(b, "brob") && b.data.size() >= 4 &&
         memcmp(b.data.data(), t, 4) == 0;
}

}  // namespace

bool ExifGetOrientation(const std::vector<uint8_t>& payload, bool* present,
                        uint32_t* orientation) {
  *present = false;
  *orientation = 1;
  Tiff t;
  if (!ParseTiff(payload, &t)) return false;
  const size_t i = FindOrientation(payload, t);
  if (i == t.count) return true;
  const size_t e = EntryPos(t, i);
  if (Get(payload, e + 2, 2, t.le) != kTypeShort ||
      Get(payload, e + 4, 4, t.le) != 1) {
    return false;
  }
  *present = true;
  *orientation = Get(payload, e + 8, 2, t.le);
  return true;
}

bool ExifSetOrientation(std::vector<uint8_t>* payload, uint32_t orientation,
                        bool* changed) {
  *changed = false;
  std::vector<uint8_t>& p = *payload;
  Tiff t;
  if (!ParseTiff(p, &t)) return false;
  const size_t idx = FindOrientation(p, t);
  if (idx < t.count) {
    const size_t e = EntryPos(t, idx);
    if (Get(p, e + 2, 2, t.le) != kTypeShort || Get(p, e + 4, 4, t.le) != 1) {
      return false;
    }
    if (orientation == 1 && EntryPos(t, t.count) + 4 == p.size()) {
      // IFD0 sits at the very end: if it is a copy appended by us, the
      // original IFD0 (same entries minus orientation) is still in place.
      const std::vector<uint8_t> orig = IfdWithout(p, t, idx);
      auto it = std::search(p.begin() + t.start + 8, p.begin() + t.ifd0,
                            orig.begin(), orig.end());
      if (it != p.begin() + t.ifd0) {
        const size_t orig_pos = static_cast<size_t>(it - p.begin());
        Put(&p, t.start + 4, 4, t.le,
            static_cast<uint32_t>(orig_pos - t.start));
        p.resize(t.ifd0);
        *changed = true;
        return true;
      }
    }
    if (Get(p, e + 8, 2, t.le) != orientation) {
      Put(&p, e + 8, 2, t.le, orientation);
      *changed = true;
    }
    return true;
  }
  if (orientation == 1) return true;  // no tag already means 1
  if (t.count == 0xffff) return false;
  const size_t new_ifd = p.size();
  if (new_ifd - t.start > 0xffffffffu) return false;
  std::vector<uint8_t> ifd(2);
  Put(&ifd, 0, 2, t.le, t.count + 1u);
  std::vector<uint8_t> entry(12, 0);
  Put(&entry, 0, 2, t.le, kOrientationTag);
  Put(&entry, 2, 2, t.le, kTypeShort);
  Put(&entry, 4, 4, t.le, 1);
  Put(&entry, 8, 2, t.le, orientation);
  bool inserted = false;
  for (size_t i = 0; i < t.count; ++i) {
    const size_t e = EntryPos(t, i);
    if (!inserted && Get(p, e, 2, t.le) > kOrientationTag) {
      ifd.insert(ifd.end(), entry.begin(), entry.end());
      inserted = true;
    }
    ifd.insert(ifd.end(), p.begin() + e, p.begin() + e + 12);
  }
  if (!inserted) ifd.insert(ifd.end(), entry.begin(), entry.end());
  const size_t next = EntryPos(t, t.count);
  ifd.insert(ifd.end(), p.begin() + next, p.begin() + next + 4);
  p.insert(p.end(), ifd.begin(), ifd.end());
  Put(&p, t.start + 4, 4, t.le, static_cast<uint32_t>(new_ifd - t.start));
  *changed = true;
  return true;
}

JpegExifSync SyncJpegReconstructionOrientation(std::vector<JxlBox>* boxes,
                                               uint32_t orientation,
                                               bool* brob_bytes_exact) {
  *brob_bytes_exact = true;
  JxlBox* jbrd = nullptr;
  JxlBox* exif = nullptr;
  for (JxlBox& b : *boxes) {
    if (!jbrd && IsType(b, "jbrd")) jbrd = &b;
    if (!exif && (IsType(b, "Exif") || IsBrobOf(b, "Exif"))) exif = &b;
  }
  if (!jbrd) return JpegExifSync::kNoJbrd;
  size_t len_pos = 0;
  uint32_t len = 0;
  // Without an Exif APP marker in jbrd, the reconstructed JPEG has no Exif.
  if (!exif || !FindJbrdExifLength(jbrd->data, &len_pos, &len)) {
    return orientation == 1 ? JpegExifSync::kUnchanged : JpegExifSync::kNoExif;
  }
  const bool brob = IsType(*exif, "brob");
  std::vector<uint8_t> payload;
  if (brob) {
#ifdef JXLTRAN_HAVE_BROTLI
    if (!BrotliDecompressBuffer(exif->data.data() + 4, exif->data.size() - 4,
                                &payload)) {
      return JpegExifSync::kFailed;
    }
#else
    return JpegExifSync::kNeedsBrotli;
#endif
  } else {
    payload = exif->data;
  }
  // libjxl: Exif box size == APP marker length field - 4.
  if (payload.size() + 4 != len) return JpegExifSync::kFailed;
  const std::vector<uint8_t> before = payload;
  bool changed = false;
  if (!ExifSetOrientation(&payload, orientation, &changed)) {
    return JpegExifSync::kFailed;
  }
  if (!changed) return JpegExifSync::kUnchanged;
  if (payload.size() + 4 > 0xffff) return JpegExifSync::kFailed;
  if (payload.size() != before.size()) {
    WriteBitsAt(&jbrd->data, len_pos, 16,
                static_cast<uint32_t>(payload.size() + 4));
  }
  if (brob) {
#ifdef JXLTRAN_HAVE_BROTLI
    std::vector<uint8_t> comp;
    bool matched = false;
    if (!BrotliRecompressLike(before, exif->data.data() + 4,
                              exif->data.size() - 4, payload, &comp,
                              &matched)) {
      return JpegExifSync::kFailed;
    }
    *brob_bytes_exact = matched;
    exif->data.resize(4);
    exif->data.insert(exif->data.end(), comp.begin(), comp.end());
#endif
  } else {
    exif->data = std::move(payload);
  }
  return JpegExifSync::kUpdated;
}

bool ContainerExifOrientation(const std::vector<JxlBox>& boxes, bool* present,
                              uint32_t* orientation, bool* brob_unreadable) {
  *brob_unreadable = false;
  for (const JxlBox& b : boxes) {
    std::vector<uint8_t> payload;
    if (IsType(b, "Exif")) {
      payload = b.data;
    } else if (IsBrobOf(b, "Exif")) {
#ifdef JXLTRAN_HAVE_BROTLI
      if (!BrotliDecompressBuffer(b.data.data() + 4, b.data.size() - 4,
                                  &payload)) {
        return false;
      }
#else
      *brob_unreadable = true;
      return false;
#endif
    } else {
      continue;
    }
    return ExifGetOrientation(payload, present, orientation);
  }
  return false;
}

}  // namespace jxltran
