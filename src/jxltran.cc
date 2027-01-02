// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// jxltran: lossless JPEG XL bitstream remuxing tool.
// Similar to jpegtran but for JXL: rewrites the container without
// decode+encode, preserving the codestream unchanged.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "box.h"
#include "cmdline.h"
#include "codestream.h"
#include "frame_header.h"
#include "image_header.h"
#include "operations.h"
#include "photon_noise.h"
#include "reversible_undo.h"
#include "opsin_adjust.h"
#include "orientation_compose.h"
#include "exif.h"
#include "printf_macros.h"
#include "restoration_filter.h"
#include "spline_io.h"
#include "toc_group_order.h"
#include "toc_layout.h"
#include "trace.h"

namespace {

// CLI value meaning "leave unchanged". Legacy alias "as-is" is still accepted.
static bool ParseKeepToken(const char* str) {
  return strcmp(str, "keep") == 0 || strcmp(str, "as-is") == 0;
}

static bool StoreExtractIccPath(const char* s, const char** out) {
  *out = s;
  return true;
}

// Reject entropy-decoded ICC codec bytes when expansion failed (varint preamble).
static bool IccBytesLookLikeIcc1(const std::vector<uint8_t>& icc) {
  if (icc.size() < 128) return false;
  if ((icc[0] & 0x80) != 0) return false;
  for (size_t i = 0; i + 4 <= icc.size() && i < 128; ++i) {
    if (icc[i] == 'a' && icc[i + 1] == 'c' && icc[i + 2] == 's' &&
        icc[i + 3] == 'p') {
      return true;
    }
  }
  return false;
}

bool ReadFile(const char* path, std::vector<uint8_t>* out) {
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "Failed to open '%s' for reading\n", path);
    return false;
  }
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (size < 0) {
    fclose(f);
    return false;
  }
  out->resize(static_cast<size_t>(size));
  if (fread(out->data(), 1, out->size(), f) != out->size()) {
    fprintf(stderr, "Failed to read '%s'\n", path);
    fclose(f);
    return false;
  }
  fclose(f);
  return true;
}

bool WriteFile(const char* path, const std::vector<uint8_t>& data) {
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "Failed to open '%s' for writing\n", path);
    return false;
  }
  if (fwrite(data.data(), 1, data.size(), f) != data.size()) {
    fprintf(stderr, "Failed to write '%s'\n", path);
    fclose(f);
    return false;
  }
  fclose(f);
  return true;
}

enum class ContainerOpt {
  kAsIs,  // keep the same format as the input
  kNo,   // bare codestream: strip container and metadata (see --container help)
  kYes,  // always wrap in a container
  kIfNeeded  // use container only when metadata boxes are present
};

enum class JxlpOpt {
  kAsIs,  // keep jxlp boxes exactly as in the input
  kSort,  // reorder jxlp boxes by counter (in-order delivery, separate boxes)
  kMerge  // sort + merge all jxlp/jxlc into a single jxlc box
};

static bool ParseContainerOpt(const char* str, ContainerOpt* out) {
  if (ParseKeepToken(str)) {
    *out = ContainerOpt::kAsIs;
    return true;
  }
  if (strcmp(str, "no") == 0) {
    *out = ContainerOpt::kNo;
    return true;
  }
  if (strcmp(str, "yes") == 0) {
    *out = ContainerOpt::kYes;
    return true;
  }
  if (strcmp(str, "if-needed") == 0) {
    *out = ContainerOpt::kIfNeeded;
    return true;
  }
  fprintf(
      stderr,
      "Unknown --container value '%s'. Expected: keep, no, yes, if-needed\n",
      str);
  return false;
}

static bool ParseJxlpOpt(const char* str, JxlpOpt* out) {
  if (ParseKeepToken(str)) {
    *out = JxlpOpt::kAsIs;
    return true;
  }
  if (strcmp(str, "sort") == 0) {
    *out = JxlpOpt::kSort;
    return true;
  }
  if (strcmp(str, "merge") == 0) {
    *out = JxlpOpt::kMerge;
    return true;
  }
  fprintf(stderr, "Unknown --jxlp value '%s'. Expected: keep, sort, merge\n",
          str);
  return false;
}

// Parse a comma-separated list of strip types into a bitmask.
// Accepted tokens: exif, xmp, jumbf, jbrd, all.
static bool ParseStripOpt(const char* str, uint32_t* out) {
  *out = 0;
  const char* p = str;
  while (p && *p) {
    const char* end = strchr(p, ',');
    size_t len = end ? static_cast<size_t>(end - p) : strlen(p);
    if (strncmp(p, "exif", len) == 0 && len == 4) {
      *out |= jxltran::kStripExif;
    } else if (strncmp(p, "xmp", len) == 0 && len == 3) {
      *out |= jxltran::kStripXmp;
    } else if (strncmp(p, "jumbf", len) == 0 && len == 5) {
      *out |= jxltran::kStripJumbf;
    } else if (strncmp(p, "jbrd", len) == 0 && len == 4) {
      *out |= jxltran::kStripJbrd;
    } else if (strncmp(p, "all", len) == 0 && len == 3) {
      *out = jxltran::kStripAll;
      return true;
    } else {
      fprintf(stderr,
              "Unknown --strip type '%.*s'. "
              "Expected: exif, xmp, jumbf, jbrd, all\n",
              static_cast<int>(len), p);
      return false;
    }
    p = end ? end + 1 : nullptr;
  }
  return true;
}

// Maps a friendly box-type name (or a raw 4-char type) to a 4-byte box type.
static bool ParseBoxType(const char* p, size_t len, std::array<char, 4>* out) {
  static const struct {
    const char* friendly;
    const char* type4;
  } kMap[] = {
      {"exif", "Exif"}, {"xmp", "xml "},  {"jumbf", "jumb"}, {"jumb", "jumb"},
      {"jbrd", "jbrd"}, {"jxlc", "jxlc"}, {"jxlp", "jxlp"},  {"jxli", "jxli"},
      {"jxll", "jxll"}, {"brob", "brob"}, {"ftyp", "ftyp"},  {nullptr, nullptr},
  };
  for (int i = 0; kMap[i].friendly; ++i) {
    if (strlen(kMap[i].friendly) == len &&
        strncmp(p, kMap[i].friendly, len) == 0) {
      memcpy(out->data(), kMap[i].type4, 4);
      return true;
    }
  }
  if (len == 4) {  // raw 4-char type
    memcpy(out->data(), p, 4);
    return true;
  }
  fprintf(stderr, "Unknown box type '%.*s'\n", static_cast<int>(len), p);
  return false;
}

static bool ParseBoxTypeList(const char* str,
                             std::vector<std::array<char, 4>>* out) {
  const char* p = str;
  while (p && *p) {
    const char* end = strchr(p, ',');
    size_t len = end ? static_cast<size_t>(end - p) : strlen(p);
    std::array<char, 4> t;
    if (!ParseBoxType(p, len, &t)) return false;
    out->push_back(t);
    p = end ? end + 1 : nullptr;
  }
  return true;
}

// Holds a box-order mode plus, for kExplicit, the ordered type list.
struct BoxOrderArg {
  jxltran::BoxOrder order = jxltran::BoxOrder::kAsIs;
  std::vector<std::array<char, 4>> types;
};

static bool ParseBoxOrderOpt(const char* str, BoxOrderArg* out) {
  if (ParseKeepToken(str)) {
    out->order = jxltran::BoxOrder::kAsIs;
    return true;
  }
  if (strcmp(str, "before-codestream") == 0) {
    out->order = jxltran::BoxOrder::kBeforeCodestream;
    return true;
  }
  if (strcmp(str, "after-codestream") == 0) {
    out->order = jxltran::BoxOrder::kAfterCodestream;
    return true;
  }
  // Otherwise treat as a comma-separated explicit type list.
  out->order = jxltran::BoxOrder::kExplicit;
  return ParseBoxTypeList(str, &out->types);
}

// Holds a brob mode plus, for kCompress, the types to compress (empty = all).
struct BrobArg {
  jxltran::BrobOpt mode = jxltran::BrobOpt::kAsIs;
  std::vector<std::array<char, 4>> types;  // empty means all eligible types
};

static bool ParseBrobOpt(const char* str, BrobArg* out) {
  if (ParseKeepToken(str)) {
    out->mode = jxltran::BrobOpt::kAsIs;
    return true;
  }
  if (strcmp(str, "decompress") == 0) {
    out->mode = jxltran::BrobOpt::kDecompress;
    return true;
  }
  if (strcmp(str, "compress") == 0) {
    out->mode = jxltran::BrobOpt::kCompress;
    return true;
  }
  if (strncmp(str, "compress:", 9) == 0) {
    out->mode = jxltran::BrobOpt::kCompress;
    return ParseBoxTypeList(str + 9, &out->types);
  }
  fprintf(stderr,
          "Unknown --brob value '%s'. "
          "Expected: keep, compress, compress:TYPE[,...], decompress\n",
          str);
  return false;
}
static bool ParseOrientationOpt(const char* s, uint32_t* out) {
  char* end;
  long v = strtol(s, &end, 10);
  if (*end != '\0') {
    fprintf(stderr,
            "orientation value: expected [1,8] or 90, 180, or 270 (degrees "
            "clockwise), got '%s'\n",
            s);
    return false;
  }
  if (v >= 1 && v <= 8) {
    *out = static_cast<uint32_t>(v);
    return true;
  }
  // Clockwise rotation aliases (EXIF tags 6, 3, 8).
  if (v == 90) {
    *out = 6;
    return true;
  }
  if (v == 180) {
    *out = 3;
    return true;
  }
  if (v == 270) {
    *out = 8;
    return true;
  }
  fprintf(stderr,
          "orientation value: expected [1,8] or 90, 180, or 270 (degrees "
          "clockwise), got '%s'\n",
          s);
  return false;
}

static bool ParseBitsPerSampleOpt(const char* s, uint32_t* out) {
  char* end;
  long v = strtol(s, &end, 10);
  if (*end != '\0' || v < 1 || v > 32) {
    fprintf(stderr,
            "--set-bits-per-sample: expected a value in [1,32], got '%s'\n", s);
    return false;
  }
  *out = static_cast<uint32_t>(v);
  return true;
}

struct OpsinFloatOpt {
  bool set = false;
  float value = 0.f;
};

static bool ParseOpsinSlider(const char* s, OpsinFloatOpt* out, const char* flag,
                             float min_v, float max_v) {
  char* end = nullptr;
  const float v = strtof(s, &end);
  if (end == s || *end != '\0') {
    fprintf(stderr, "jxltran: %s: expected a number, got '%s'\n", flag, s);
    return false;
  }
  if (v < min_v || v > max_v) {
    fprintf(stderr, "jxltran: %s: value %g out of range [%g, %g]\n", flag,
            static_cast<double>(v), static_cast<double>(min_v),
            static_cast<double>(max_v));
    return false;
  }
  out->set = true;
  out->value = v;
  return true;
}

static bool ParseOpsinExposureOpt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-exposure", -10.f, 10.f);
}

static bool ParseOpsinTempOpt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-temperature", -100.f, 100.f);
}

static bool ParseOpsinTintOpt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-tint", -100.f, 100.f);
}

static bool ParseOpsinHueOpt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-hue", -100.f, 100.f);
}

static bool ParseOpsinBiasXOpt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-bias-x", -0.003f, 0.003f);
}

static bool ParseOpsinBiasYOpt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-bias-y", -0.003f, 0.003f);
}

static bool ParseOpsinBiasBOpt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-bias-b", -0.03f, 0.03f);
}

static bool ParseOpsinQuantBias0Opt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-quant-bias-0", -20.f, 20.f);
}
static bool ParseOpsinQuantBias1Opt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-quant-bias-1", -20.f, 20.f);
}
static bool ParseOpsinQuantBias2Opt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-quant-bias-2", -20.f, 20.f);
}
static bool ParseOpsinQuantBias3Opt(const char* s, OpsinFloatOpt* out) {
  return ParseOpsinSlider(s, out, "--opsin-quant-bias-3", -20.f, 20.f);
}

struct NumLoopsArg {
  bool set = false;
  uint32_t value = 0;
};

static bool ParseNumLoopsOpt(const char* s, NumLoopsArg* out) {
  char* end;
  long v = strtol(s, &end, 10);
  if (*end != '\0' || v < 0) {
    fprintf(stderr,
            "--set-num-loops: expected a non-negative integer, got '%s'\n", s);
    return false;
  }
  out->set = true;
  out->value = static_cast<uint32_t>(v);
  return true;
}

struct MainFloatArg {
  bool set = false;
  uint32_t value = 0;  // 0 or 1
};

static bool ParseMainFloatOpt(const char* s, MainFloatArg* out) {
  char* end;
  unsigned long v = strtoul(s, &end, 10);
  if (end == s || *end != '\0' || (v != 0 && v != 1)) {
    fprintf(stderr,
            "jxltran: --set-main-float: expected 0 or 1, got '%s'\n", s);
    return false;
  }
  out->set = true;
  out->value = static_cast<uint32_t>(v);
  return true;
}

struct MainExpArg {
  bool set = false;
  uint32_t value = 5;
};

static bool ParseMainExpOpt(const char* s, MainExpArg* out) {
  char* end;
  unsigned long v = strtoul(s, &end, 10);
  if (end == s || *end != '\0' || v < 2 || v > 8) {
    fprintf(stderr,
            "jxltran: --set-main-exp: expected integer 2..8, got '%s'\n", s);
    return false;
  }
  out->set = true;
  out->value = static_cast<uint32_t>(v);
  return true;
}

struct TpsArg {
  bool set = false;
  // If true, |percent_value| is resolved against the file's current TPS after
  // ReadCodestream; then cleared and |numerator|/|denominator| are filled.
  bool relative_percent = false;
  double percent_value = 100.0;
  uint32_t numerator = 1;
  uint32_t denominator = 1;
};

static bool ParseTpsOpt(const char* s, TpsArg* out) {
  size_t len = strlen(s);
  while (len > 0 && std::isspace(static_cast<unsigned char>(s[len - 1]))) {
    --len;
  }
  if (len == 0) {
    fprintf(stderr, "--set-tps: empty value\n");
    return false;
  }
  if (s[len - 1] == '%') {
    const char* const pct = s + len - 1;
    char* end = nullptr;
    const double value = strtod(s, &end);
    while (end < pct && std::isspace(static_cast<unsigned char>(*end))) {
      ++end;
    }
    if (end != pct || !(value > 0.0)) {
      fprintf(stderr,
              "--set-tps: expected a positive percentage (e.g. 50%%), got "
              "'%s'\n",
              s);
      return false;
    }
    out->set = true;
    out->relative_percent = true;
    out->percent_value = value;
    out->numerator = 1;
    out->denominator = 1;
    return true;
  }

  char* slash = const_cast<char*>(strchr(s, '/'));
  char* end;
  long num = strtol(s, &end, 10);
  if (num <= 0 || (end != slash && *end != '\0')) {
    fprintf(stderr,
            "--set-tps: expected a positive percentage (e.g. 50%%), a positive "
            "integer N, or N/D, got '%s'\n",
            s);
    return false;
  }
  long den = 1;
  if (slash) {
    den = strtol(slash + 1, &end, 10);
    if (den <= 0 || *end != '\0') {
      fprintf(stderr,
              "--set-tps: expected a positive percentage (e.g. 50%%), a "
              "positive integer N, or N/D, got "
              "'%s'\n",
              s);
      return false;
    }
  }
  out->set = true;
  out->relative_percent = false;
  out->numerator = static_cast<uint32_t>(num);
  out->denominator = static_cast<uint32_t>(den);
  return true;
}

struct IntensityTargetArg {
  bool set = false;
  bool to_default_bundle = false;
  float nits = 0.f;
};

static bool ParseIntensityTargetOpt(const char* s, IntensityTargetArg* out) {
  if (s == nullptr || *s == '\0') {
    fprintf(stderr, "jxltran: --set-intensity-target: empty value\n");
    return false;
  }
  if (strcasecmp(s, "default") == 0) {
    out->set = true;
    out->to_default_bundle = true;
    out->nits = 0.f;
    return true;
  }
  char* end = nullptr;
  const float v = strtof(s, &end);
  if (end == s || *end != '\0') {
    fprintf(stderr,
            "jxltran: --set-intensity-target: expected a finite number > 0 "
            "(nits) or 'default', got '%s'\n",
            s);
    return false;
  }
  if (!std::isfinite(v) || !(v > 0.f)) {
    fprintf(stderr,
            "jxltran: --set-intensity-target: value must be finite and > 0; "
            "use 'default' for the implicit default tone-mapping bundle, got "
            "'%s'\n",
            s);
    return false;
  }
  out->set = true;
  out->to_default_bundle = false;
  out->nits = v;
  return true;
}

static bool ResolveTpsPercentFromMetadata(const jxltran::ImageMetadata& meta,
                                          TpsArg* tps) {
  if (!tps->relative_percent) return true;
  if (!meta.have_animation) {
    fprintf(stderr,
            "jxltran: --set-tps: percentage values require an animated image "
            "(have_animation=true)\n");
    return false;
  }
  const uint32_t on = meta.animation.tps_numerator;
  const uint32_t od = meta.animation.tps_denominator;
  if (on == 0 || od == 0) {
    fprintf(stderr,
            "jxltran: --set-tps: ticks per second in file is zero/invalid\n");
    return false;
  }
  const double cur = static_cast<double>(on) / static_cast<double>(od);
  const double next = cur * (tps->percent_value / 100.0);
  if (!(next > 0.0) || !std::isfinite(next)) {
    fprintf(stderr, "jxltran: --set-tps: invalid scaled TPS\n");
    return false;
  }
  constexpr uint64_t kScale = 1000000;
  uint64_t n = static_cast<uint64_t>(std::llround(next * kScale));
  uint64_t d = kScale;
  if (n == 0) n = 1;
  uint64_t g = std::gcd(n, d);
  n /= g;
  d /= g;
  if (n > std::numeric_limits<uint32_t>::max() ||
      d > std::numeric_limits<uint32_t>::max()) {
    fprintf(
        stderr,
        "jxltran: --set-tps: scaled TPS exceeds uint32 range; try a smaller "
        "percentage or use N/D\n");
    return false;
  }
  tps->relative_percent = false;
  tps->numerator = static_cast<uint32_t>(n);
  tps->denominator = static_cast<uint32_t>(d);
  return true;
}

// WxH or WxH followed by two signed offsets (e.g. 3000x2000+500+500,
// 4000x3000-500-500). Output pixel (px,py) shows input (px+X, py+Y).
struct CropArg {
  bool set = false;
  int32_t x = 0, y = 0;
  uint32_t w = 0, h = 0;
};

static bool ParseCropOpt(const char* s, CropArg* out) {
  unsigned wu = 0, hu = 0;
  int consumed = 0;
  if (sscanf(s, "%ux%u%n", &wu, &hu, &consumed) != 2 || wu == 0 || hu == 0) {
    fprintf(stderr,
            "--crop: expected WxH or WxH with two signed offsets "
            "(e.g. 3000x2000+500+500), got '%s'\n",
            s);
    return false;
  }
  const char* tail = s + consumed;
  int32_t x = 0, y = 0;
  if (*tail != '\0') {
    char* endx = nullptr;
    long xl = strtol(tail, &endx, 10);
    if (endx == tail) {
      fprintf(stderr, "--crop: invalid X offset in '%s'\n", s);
      return false;
    }
    char* endy = nullptr;
    long yl = strtol(endx, &endy, 10);
    if (endy == endx) {
      fprintf(stderr,
              "--crop: expected two signed offsets after WxH (e.g. "
              "3000x2000+500+500), got '%s'\n",
              s);
      return false;
    }
    if (*endy != '\0') {
      fprintf(stderr, "--crop: trailing garbage after offsets in '%s'\n", s);
      return false;
    }
    if (xl < INT32_MIN || xl > INT32_MAX || yl < INT32_MIN || yl > INT32_MAX) {
      fprintf(stderr, "--crop: offsets out of range in '%s'\n", s);
      return false;
    }
    x = static_cast<int32_t>(xl);
    y = static_cast<int32_t>(yl);
  }
  out->set = true;
  out->w = wu;
  out->h = hu;
  out->x = x;
  out->y = y;
  return true;
}

static void PatchFtypMinorVersion(std::vector<jxltran::JxlBox>* boxes,
                                  uint32_t version) {
  for (auto& box : *boxes) {
    if (memcmp(box.type, "ftyp", 4) == 0 && box.data.size() >= 8) {
      box.data[4] = (version >> 24) & 0xFF;
      box.data[5] = (version >> 16) & 0xFF;
      box.data[6] = (version >> 8) & 0xFF;
      box.data[7] = version & 0xFF;
      break;
    }
  }
}

static bool ParseGabBlur(const char* s, jxltran::GabArgs* out) {
  char* end = nullptr;
  const float v = strtof(s, &end);
  if (end == s || *end != '\0' || v < 0.f) {
    fprintf(stderr,
            "jxltran: --gab-blur expects a non-negative float, got '%s'\n", s);
    return false;
  }
  out->kind = jxltran::GabArgs::Kind::kBlur;
  out->amount = v;
  return true;
}

static bool ParseGabSharpen(const char* s, jxltran::GabArgs* out) {
  char* end = nullptr;
  const float v = strtof(s, &end);
  if (end == s || *end != '\0' || v < 0.f) {
    fprintf(stderr,
            "jxltran: --gab-sharpen expects a non-negative float, got '%s'\n",
            s);
    return false;
  }
  out->kind = jxltran::GabArgs::Kind::kSharpen;
  out->amount = v;
  return true;
}

static bool ParseGabWeights(const char* s, jxltran::GabArgs* out) {
  float c[6];
  const int n = std::sscanf(s, "%f,%f,%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3],
                            &c[4], &c[5]);
  if (n != 6) {
    fprintf(stderr,
            "jxltran: --gab-weights expects six comma-separated floats "
            "(gab_x_weight1,2, gab_y_weight1,2, gab_b_weight1,2), got '%s'\n",
            s);
    return false;
  }
  out->kind = jxltran::GabArgs::Kind::kCustom;
  std::memcpy(out->custom, c, sizeof(c));
  return true;
}

static bool StoreGabStringArg(const char* s, const char** out) {
  *out = s;
  return true;
}

struct PhotonIsoArg {
  bool set = false;
  float iso = 0.f;
};

struct EpfItersArg {
  bool set = false;
  uint32_t iters = 0;
};

static bool ParseEpfItersOpt(const char* s, EpfItersArg* out) {
  char* end = nullptr;
  const unsigned long v = strtoul(s, &end, 10);
  if (end == s || *end != '\0' || v > 3ul) {
    fprintf(stderr,
            "jxltran: --set-epf-iters expects 0, 1, 2, or 3, got '%s'\n", s);
    return false;
  }
  out->set = true;
  out->iters = static_cast<uint32_t>(v);
  return true;
}

struct LfSmoothingArg {
  bool set = false;
  bool on = false;
};

static bool ParseLfSmoothingOpt(const char* s, LfSmoothingArg* out) {
  if (strcmp(s, "on") == 0 || strcmp(s, "1") == 0) {
    out->on = true;
  } else if (strcmp(s, "off") == 0 || strcmp(s, "0") == 0) {
    out->on = false;
  } else {
    fprintf(stderr, "jxltran: --set-lf-smoothing expects on or off, got '%s'\n",
            s);
    return false;
  }
  out->set = true;
  return true;
}

struct LoopFilterArg {
  bool set = false;
  std::vector<jxltran::LoopFilterChange> changes;
};

// SPEC or FRAME:SPEC[,FRAME:SPEC...]; SPEC is "default" or hex.
static bool ParseLoopFilterOpt(const char* s, LoopFilterArg* out) {
  out->changes.clear();
  const std::string all(s);
  size_t start = 0;
  while (start <= all.size()) {
    size_t end = all.find(',', start);
    if (end == std::string::npos) end = all.size();
    const std::string tok = all.substr(start, end - start);
    jxltran::LoopFilterChange ch;
    std::string spec = tok;
    const size_t colon = tok.find(':');
    if (colon != std::string::npos) {
      char* e = nullptr;
      const unsigned long long fi = strtoull(tok.c_str(), &e, 10);
      if (e != tok.c_str() + colon) {
        fprintf(stderr, "jxltran: --set-loop-filter: bad frame index in '%s'\n",
                tok.c_str());
        return false;
      }
      ch.frame_index = static_cast<size_t>(fi);
      spec = tok.substr(colon + 1);
    }
    if (!jxltran::ParseLoopFilterSpec(spec.c_str(), &ch.spec)) {
      fprintf(stderr,
              "jxltran: --set-loop-filter expects 'default' or a hex loop "
              "filter bundle, got '%s'\n",
              spec.c_str());
      return false;
    }
    out->changes.push_back(std::move(ch));
    start = end + 1;
  }
  out->set = true;
  return true;
}

struct EpfAmpScaleArg {
  bool set = false;
  float factor = 1.f;
};

static bool ParseEpfAmpScaleOpt(const char* s, EpfAmpScaleArg* out) {
  char* end = nullptr;
  const float v = strtof(s, &end);
  if (end == s || *end != '\0' || !(v > 0.f) || !std::isfinite(v)) {
    fprintf(stderr,
            "jxltran: --set-epf-amplitude-scale expects a positive finite float, "
            "got '%s'\n",
            s);
    return false;
  }
  out->set = true;
  out->factor = v;
  return true;
}

struct EpfUniformArg {
  bool set = false;
  float value = 0.f;
};

static bool ParseEpfUniformOpt(const char* s, EpfUniformArg* out) {
  char* end = nullptr;
  const float v = strtof(s, &end);
  if (end == s || *end != '\0' || !std::isfinite(v) || v < 0.f || v > 1.f) {
    fprintf(stderr,
            "jxltran: --set-epf-uniformity expects a float in [0,1], got '%s'\n",
            s);
    return false;
  }
  out->set = true;
  out->value = v;
  return true;
}

static bool ParsePhotonIsoOpt(const char* s, PhotonIsoArg* out) {
  char* end = nullptr;
  const float v = strtof(s, &end);
  if (end == s || *end != '\0' || v < 0.f || !std::isfinite(v)) {
    fprintf(stderr,
            "jxltran: --set-photon-noise-iso expects a non-negative finite "
            "float (0 = remove synthetic noise, >0 = nominal ISO), got '%s'\n",
            s);
    return false;
  }
  out->set = true;
  out->iso = v;
  return true;
}

struct SetLfDcQuantArg {
  bool set = false;
  std::vector<jxltran::LfDcQuantChange> changes;
};

// SPEC or FRAME:SPEC[,FRAME:SPEC...]; SPEC is "default" or 12 hex digits.
static bool ParseSetLfDcQuantOpt(const char* s, SetLfDcQuantArg* out) {
  out->changes.clear();
  const std::string all(s);
  size_t start = 0;
  while (start <= all.size()) {
    size_t end = all.find(',', start);
    if (end == std::string::npos) end = all.size();
    const std::string tok = all.substr(start, end - start);
    jxltran::LfDcQuantChange ch;
    std::string spec = tok;
    const size_t colon = tok.find(':');
    if (colon != std::string::npos) {
      char* e = nullptr;
      const unsigned long long fi = strtoull(tok.c_str(), &e, 10);
      if (e != tok.c_str() + colon) {
        fprintf(stderr, "jxltran: --set-lf-dc-quant: bad frame index in '%s'\n",
                tok.c_str());
        return false;
      }
      ch.frame_index = static_cast<size_t>(fi);
      spec = tok.substr(colon + 1);
    }
    if (!jxltran::ParseLfDcQuantSpec(spec.c_str(), &ch.spec)) {
      fprintf(stderr,
              "jxltran: --set-lf-dc-quant expects 'default' or 12 hex digits "
              "(three positive finite F16 values), got '%s'\n",
              spec.c_str());
      return false;
    }
    out->changes.push_back(std::move(ch));
    start = end + 1;
  }
  out->set = true;
  return true;
}

struct SaturationArg {
  bool set = false;
  float value = 1.f;
};

static bool ParseSaturationOpt(const char* s, SaturationArg* out) {
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (end == s || *end != '\0' || !std::isfinite(v) || v < 0.0) {
    fprintf(stderr,
            "jxltran: --saturation expects a non-negative finite float (1 = "
            "unchanged, 0 = greyscale, 0.5 = half, 2 = double), got '%s'\n",
            s);
    return false;
  }
  out->set = true;
  out->value = static_cast<float>(v);
  return true;
}

enum class SaturationMethod { kAuto, kOpsin, kDequant };

static bool ParseSaturationMethodOpt(const char* s, SaturationMethod* out) {
  if (std::strcmp(s, "opsin") == 0) {
    *out = SaturationMethod::kOpsin;
  } else if (std::strcmp(s, "dequant") == 0) {
    *out = SaturationMethod::kDequant;
  } else {
    fprintf(stderr,
            "jxltran: --saturation-method expects 'opsin' or 'dequant', got "
            "'%s'\n",
            s);
    return false;
  }
  return true;
}

// FRAME:SPEC[,FRAME:SPEC...] or SPEC (all frames); SPEC parsed by |parse|.
template <typename Change, typename ParseFn>
static bool ParseFrameSpecList(const char* s, const char* opt,
                               const char* expect, ParseFn parse,
                               std::vector<Change>* out) {
  out->clear();
  const std::string all(s);
  size_t start = 0;
  while (start <= all.size()) {
    size_t end = all.find(',', start);
    if (end == std::string::npos) end = all.size();
    const std::string tok = all.substr(start, end - start);
    Change ch;
    std::string spec = tok;
    const size_t colon = tok.find(':');
    if (colon != std::string::npos) {
      char* e = nullptr;
      const unsigned long long fi = strtoull(tok.c_str(), &e, 10);
      if (colon == 0 || e != tok.c_str() + colon) {
        fprintf(stderr, "jxltran: %s: bad frame index in '%s'\n", opt,
                tok.c_str());
        return false;
      }
      ch.frame_index = static_cast<size_t>(fi);
      spec = tok.substr(colon + 1);
    }
    if (!parse(spec.c_str(), &ch)) {
      fprintf(stderr, "jxltran: %s expects %s, got '%s'\n", opt, expect,
              spec.c_str());
      return false;
    }
    out->push_back(std::move(ch));
    start = end + 1;
  }
  return true;
}

struct SetQmScaleArg {
  bool set = false;
  std::vector<jxltran::QmScaleChange> changes;
};

static bool ParseSetQmScaleOpt(const char* s, SetQmScaleArg* out) {
  out->set = ParseFrameSpecList(
      s, "--set-qm-scale", "'X/B' with X, B in 0..7",
      [](const char* spec, jxltran::QmScaleChange* ch) {
        return jxltran::ParseQmScaleSpec(spec, &ch->x, &ch->b);
      },
      &out->changes);
  return out->set;
}

struct SetLfChanCorrArg {
  bool set = false;
  std::vector<jxltran::LfChanCorrChange> changes;
};

static bool ParseSetLfChanCorrOpt(const char* s, SetLfChanCorrArg* out) {
  out->set = ParseFrameSpecList(
      s, "--set-lf-chan-corr",
      "'default' or CF/BX/BB/XLF/BLF[/sN] (BX, BB: 4 hex digits F16)",
      [](const char* spec, jxltran::LfChanCorrChange* ch) {
        return jxltran::ParseLfChanCorrSpec(spec, &ch->cc);
      },
      &out->changes);
  return out->set;
}

struct LfDcQuantMulArg {
  bool set = false;
  float mx = 1.f;
  float my = 1.f;
  float mb = 1.f;
};

static bool ParseLfDcQuantMulOpt(const char* s, LfDcQuantMulArg* out) {
  char* e1 = nullptr;
  const double xd = std::strtod(s, &e1);
  if (e1 == s || *e1 != ',') {
    fprintf(stderr,
            "jxltran: --lf-dc-quant-mul expects three comma-separated floats "
            "(X,Y,B multipliers; 1 = unchanged), got '%s'\n",
            s);
    return false;
  }
  char* e2 = nullptr;
  const double yd = std::strtod(e1 + 1, &e2);
  if (e2 == e1 + 1 || *e2 != ',') {
    fprintf(stderr,
            "jxltran: --lf-dc-quant-mul expects three comma-separated floats "
            "(X,Y,B multipliers; 1 = unchanged), got '%s'\n",
            s);
    return false;
  }
  char* e3 = nullptr;
  const double bd = std::strtod(e2 + 1, &e3);
  if (e3 == e2 + 1 || *e3 != '\0') {
    fprintf(stderr,
            "jxltran: --lf-dc-quant-mul expects three comma-separated floats "
            "(X,Y,B multipliers; 1 = unchanged), got '%s'\n",
            s);
    return false;
  }
  const float x = static_cast<float>(xd);
  const float y = static_cast<float>(yd);
  const float b = static_cast<float>(bd);
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(b)) {
    fprintf(stderr,
            "jxltran: --lf-dc-quant-mul: each value must be finite, got '%s'\n", s);
    return false;
  }
  if (x <= 0.f || y <= 0.f || b <= 0.f) {
    fprintf(stderr,
            "jxltran: --lf-dc-quant-mul: each value must be positive (decoder "
            "rejects non-positive LF dequant), got '%s'\n",
            s);
    return false;
  }
  out->set = true;
  out->mx = x;
  out->my = y;
  out->mb = b;
  return true;
}

struct LfGlobalScaleArg {
  bool set = false;
  uint32_t value = 0;
};

static bool ParseLfGlobalScaleOpt(const char* s, LfGlobalScaleArg* out) {
  char* end = nullptr;
  unsigned long v = strtoul(s, &end, 10);
  if (end == s || *end != '\0' || v < 1ul || v > 73728ul) {
    fprintf(stderr,
            "jxltran: --lf-global-scale expects an integer 1..73728, got '%s'\n",
            s);
    return false;
  }
  out->set = true;
  out->value = static_cast<uint32_t>(v);
  return true;
}

struct FramesArg {
  bool set = false;
  /** Sorted unique indices; used with --frames for per-frame filters. */
  std::vector<size_t> indices;
  /** First-mention order without duplicates; legacy use with --keep-listed-frames
   * when --keep-frames is omitted. */
  std::vector<size_t> indices_ordered;
};

static bool ParseFramesArg(const char* s, FramesArg* out) {
  out->set = true;
  out->indices.clear();
  out->indices_ordered.clear();
  if (s == nullptr || s[0] == '\0') {
    fprintf(stderr,
            "jxltran: --frames expects a comma-separated list of non-negative "
            "integers (codestream frame indices, 0-based)\n");
    return false;
  }
  const char* p = s;
  while (*p != '\0') {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    char* end = nullptr;
    unsigned long v = strtoul(p, &end, 10);
    if (end == p) {
      fprintf(stderr, "jxltran: --frames: invalid integer near '%s'\n", p);
      return false;
    }
    if (v > static_cast<unsigned long>(
            (std::numeric_limits<size_t>::max)())) {
      fprintf(stderr, "jxltran: --frames: frame index out of range near '%s'\n",
              p);
      return false;
    }
    const size_t idx = static_cast<size_t>(v);
    bool seen = false;
    for (size_t x : out->indices_ordered) {
      if (x == idx) {
        seen = true;
        break;
      }
    }
    if (!seen) out->indices_ordered.push_back(idx);
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == ',') {
      ++p;
      continue;
    }
    if (*p == '\0') break;
    fprintf(stderr,
            "jxltran: --frames: expected end of list or ',' before '%s'\n", p);
    return false;
  }
  if (out->indices_ordered.empty()) {
    fprintf(stderr, "jxltran: --frames needs at least one frame index\n");
    return false;
  }
  out->indices = out->indices_ordered;
  std::sort(out->indices.begin(), out->indices.end());
  return true;
}

struct LfGlobalScaleUnpadArg {
  bool set = false;
  std::vector<std::pair<size_t, uint8_t>> pairs;  // (frame, 1..7 bits)
};

static bool ParseLfGlobalScaleUnpadArg(const char* s, LfGlobalScaleUnpadArg* out) {
  out->set = true;
  out->pairs.clear();
  const std::string all(s == nullptr ? "" : s);
  size_t start = 0;
  while (start <= all.size()) {
    size_t end = all.find(',', start);
    if (end == std::string::npos) end = all.size();
    const std::string tok = all.substr(start, end - start);
    char* e1 = nullptr;
    const unsigned long fi = strtoul(tok.c_str(), &e1, 10);
    char* e2 = nullptr;
    const unsigned long n =
        (e1 != tok.c_str() && *e1 == ':') ? strtoul(e1 + 1, &e2, 10) : 0;
    if (e2 == nullptr || e2 == e1 + 1 || *e2 != '\0' || n < 1 || n > 7) {
      fprintf(stderr,
              "jxltran: --lf-global-unpad expects FRAME:BITS[,...] with "
              "BITS 1..7, got '%s'\n",
              tok.c_str());
      return false;
    }
    out->pairs.emplace_back(static_cast<size_t>(fi), static_cast<uint8_t>(n));
    start = end + 1;
  }
  return true;
}

struct LfChunk0TailTrimArg {
  bool set = false;
  /** (codestream frame index, trim 1..255 whole tail bytes of physical chunk0). */
  std::vector<std::pair<size_t, uint8_t>> pairs;
};

static bool ParseLfChunk0TailTrimArg(const char* s, LfChunk0TailTrimArg* out) {
  out->set = true;
  out->pairs.clear();
  if (s == nullptr || s[0] == '\0') {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes expects "
            "FRAME:BYTES[,FRAME:BYTES] (BYTES is 1..255)\n");
    return false;
  }
  const char* p = s;
  while (*p != '\0') {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    char* end = nullptr;
    unsigned long fi = strtoul(p, &end, 10);
    if (end == p) {
      fprintf(stderr,
              "jxltran: --lf-global-chunk0-tail-trim-bytes: invalid frame index "
              "near '%s'\n",
              p);
      return false;
    }
    if (fi > static_cast<unsigned long>((std::numeric_limits<size_t>::max)())) {
      fprintf(stderr,
              "jxltran: --lf-global-chunk0-tail-trim-bytes: frame index out of "
              "range near '%s'\n",
              p);
      return false;
    }
    if (*end != ':') {
      fprintf(stderr,
              "jxltran: --lf-global-chunk0-tail-trim-bytes: expected ':' after "
              "frame index near '%s'\n",
              end);
      return false;
    }
    p = end + 1;
    unsigned long tb = strtoul(p, &end, 10);
    if (end == p || (*end != '\0' && *end != ',' && *end != ' ' && *end != '\t')) {
      fprintf(stderr,
              "jxltran: --lf-global-chunk0-tail-trim-bytes: invalid byte count "
              "near '%s'\n",
              p);
      return false;
    }
    if (tb < 1 || tb > 255) {
      fprintf(stderr,
              "jxltran: --lf-global-chunk0-tail-trim-bytes: byte count must be 1..255 "
              "(got %lu)\n",
              static_cast<unsigned long>(tb));
      return false;
    }
    const size_t frame_i = static_cast<size_t>(fi);
    for (const auto& pr : out->pairs) {
      if (pr.first == frame_i) {
        fprintf(stderr,
                "jxltran: --lf-global-chunk0-tail-trim-bytes: duplicate frame "
                "%" PRIuS "\n",
                frame_i);
        return false;
      }
    }
    out->pairs.emplace_back(frame_i, static_cast<uint8_t>(tb));
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == ',') {
      ++p;
      continue;
    }
    if (*p == '\0') break;
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes: expected ',' or end "
            "near '%s'\n",
            p);
    return false;
  }
  if (out->pairs.empty()) {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes needs at least one "
            "FRAME:BYTES entry\n");
    return false;
  }
  return true;
}

struct SplineBitsArg {
  bool set = false;
  struct Entry {
    size_t frame = 0;
    size_t nbits = 0;
    std::vector<uint8_t> bytes;
  };
  std::vector<Entry> entries;
};

// FRAME:NBITS:HEX[,...]; bytes in codestream order, bits LSB-first.
static bool ParseSplineBitsArg(const char* s, SplineBitsArg* out) {
  out->set = true;
  out->entries.clear();
  const auto hexval = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  const char* p = (s == nullptr) ? "" : s;
  while (*p != '\0') {
    SplineBitsArg::Entry e;
    char* end = nullptr;
    e.frame = strtoul(p, &end, 10);
    if (end == p || *end != ':') break;
    p = end + 1;
    e.nbits = strtoul(p, &end, 10);
    if (end == p) break;
    p = end;
    if (*p == ':') {
      ++p;
      while (hexval(p[0]) >= 0 && hexval(p[1]) >= 0) {
        e.bytes.push_back(static_cast<uint8_t>(hexval(p[0]) * 16 + hexval(p[1])));
        p += 2;
      }
    }
    if (e.bytes.size() != (e.nbits + 7) / 8) break;
    for (const auto& o : out->entries) {
      if (o.frame == e.frame) {
        fprintf(stderr, "jxltran: duplicate frame %" PRIuS " in FRAME:NBITS:HEX list\n",
                e.frame);
        return false;
      }
    }
    out->entries.push_back(std::move(e));
    if (*p == ',') {
      ++p;
      continue;
    }
    if (*p == '\0') return true;
    break;
  }
  fprintf(stderr,
          "jxltran: expected FRAME:NBITS:HEX[,...] with ceil(NBITS/8) hex "
          "bytes\n");
  return false;
}

struct KeepFramesArg {
  bool set = false;
  std::vector<size_t> indices;
  std::vector<size_t> indices_ordered;
};

static bool ParseKeepFramesArg(const char* s, KeepFramesArg* out) {
  out->set = true;
  out->indices.clear();
  out->indices_ordered.clear();
  if (s == nullptr || s[0] == '\0') {
    fprintf(stderr,
            "jxltran: --keep-frames expects a comma-separated list of non-negative "
            "integers (codestream frame indices, 0-based)\n");
    return false;
  }
  const char* p = s;
  while (*p != '\0') {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    char* end = nullptr;
    unsigned long v = strtoul(p, &end, 10);
    if (end == p) {
      fprintf(stderr, "jxltran: --keep-frames: invalid integer near '%s'\n", p);
      return false;
    }
    if (v > static_cast<unsigned long>(
            (std::numeric_limits<size_t>::max)())) {
      fprintf(stderr,
              "jxltran: --keep-frames: frame index out of range near '%s'\n", p);
      return false;
    }
    out->indices_ordered.push_back(static_cast<size_t>(v));
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == ',') {
      ++p;
      continue;
    }
    if (*p == '\0') break;
    fprintf(stderr,
            "jxltran: --keep-frames: expected end of list or ',' before '%s'\n", p);
    return false;
  }
  if (out->indices_ordered.empty()) {
    fprintf(stderr, "jxltran: --keep-frames needs at least one frame index\n");
    return false;
  }
  out->indices = out->indices_ordered;
  std::sort(out->indices.begin(), out->indices.end());
  out->indices.erase(std::unique(out->indices.begin(), out->indices.end()),
                     out->indices.end());
  return true;
}

struct SetFrameBlendsArg {
  bool set = false;
  std::vector<jxltran::FrameBlendOverride> overrides;
};

struct SetFrameDurationsArg {
  bool set = false;
  std::vector<std::pair<size_t, uint32_t>> pairs;
};

struct SetFrameNamesArg {
  bool set = false;
  std::vector<std::pair<size_t, std::vector<uint8_t>>> pairs;
};

struct SetFrameTypesArg {
  bool set = false;
  std::vector<jxltran::FrameTypeChange> pairs;
};

struct SetFrameRegionsArg {
  bool set = false;
  std::vector<std::pair<size_t, CropArg>> pairs;
};

static int HexNibbleForFrameName(const char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

static bool ParseSetFrameNamesArg(const char* s, SetFrameNamesArg* out) {
  out->set = true;
  out->pairs.clear();
  if (s == nullptr || s[0] == '\0') {
    fprintf(stderr,
            "jxltran: --set-frame-names expects INDEX:VALUE pairs "
            "(comma-separated); VALUE is an even-length hex string (UTF-8 bytes, "
            "same as --info name_hex=), a literal UTF-8 run when it is not "
            "even-length all-hex, or a double-quoted literal (spaces, commas, "
            "hex-like ASCII, …; use \\\" and \\\\ inside quotes); use INDEX: "
            "alone to clear the name\n");
    return false;
  }
  const char* p = s;
  while (*p != '\0') {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    char* end = nullptr;
    unsigned long fi = strtoul(p, &end, 10);
    if (end == p) {
      fprintf(stderr,
              "jxltran: --set-frame-names: expected frame index near '%s'\n",
              p);
      return false;
    }
    if (fi > static_cast<unsigned long>(
            (std::numeric_limits<size_t>::max)())) {
      fprintf(stderr,
              "jxltran: --set-frame-names: frame index out of range near '%s'\n",
              p);
      return false;
    }
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != ':') {
      fprintf(stderr,
              "jxltran: --set-frame-names: expected ':' after frame index near "
              "'%s'\n",
              p);
      return false;
    }
    ++p;
    while (*p == ' ' || *p == '\t') ++p;
    std::vector<uint8_t> name;
    if (*p == '"') {
      ++p;
      for (;;) {
        if (*p == '\0') {
          fprintf(stderr,
                  "jxltran: --set-frame-names: unterminated quoted value in "
                  "'%s'\n",
                  s);
          return false;
        }
        if (*p == '"') {
          ++p;
          break;
        }
        if (*p == '\\' && p[1] != '\0') {
          ++p;
          name.push_back(static_cast<uint8_t>(*p++));
          continue;
        }
        name.push_back(static_cast<uint8_t>(*p++));
      }
    } else {
      const char* tok_start = p;
      while (*p != '\0' && *p != ',') ++p;
      const char* tok_end = p;
      while (tok_end > tok_start &&
             (tok_end[-1] == ' ' || tok_end[-1] == '\t')) {
        --tok_end;
      }
      const size_t len = static_cast<size_t>(tok_end - tok_start);
      if (len == 0) {
        // clear
      } else {
        bool all_hex = true;
        for (size_t i = 0; i < len; ++i) {
          if (!std::isxdigit(static_cast<unsigned char>(tok_start[i]))) {
            all_hex = false;
            break;
          }
        }
        if (all_hex && (len % 2) == 0) {
          name.reserve(len / 2);
          for (size_t i = 0; i < len; i += 2) {
            const int hi = HexNibbleForFrameName(tok_start[i]);
            const int lo = HexNibbleForFrameName(tok_start[i + 1]);
            if (hi < 0 || lo < 0) {
              fprintf(stderr,
                      "jxltran: --set-frame-names: invalid hex near '%.*s'\n",
                      static_cast<int>(len), tok_start);
              return false;
            }
            name.push_back(static_cast<uint8_t>((hi << 4) | lo));
          }
        } else {
          name.assign(reinterpret_cast<const uint8_t*>(tok_start),
                      reinterpret_cast<const uint8_t*>(tok_start) + len);
        }
      }
    }
    out->pairs.emplace_back(static_cast<size_t>(fi), std::move(name));
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == ',') {
      ++p;
      continue;
    }
    if (*p == '\0') break;
    fprintf(stderr,
            "jxltran: --set-frame-names: expected ',' or end of string near "
            "'%s'\n",
            p);
    return false;
  }
  if (out->pairs.empty()) {
    fprintf(stderr, "jxltran: --set-frame-names needs at least one pair\n");
    return false;
  }
  return true;
}

static bool ParseBlendModeToken(const char* token, uint32_t* mode_out) {
  char* end = nullptr;
  unsigned long v = strtoul(token, &end, 10);
  if (end != token && *end == '\0') {
    if (v <= 4u) {
      *mode_out = static_cast<uint32_t>(v);
      return true;
    }
    fprintf(stderr,
            "jxltran: blend mode must be 0–4 or a slug (replace, add, …), got "
            "'%s'\n",
            token);
    return false;
  }
  if (strcmp(token, "replace") == 0) {
    *mode_out = 0;
    return true;
  }
  if (strcmp(token, "add") == 0) {
    *mode_out = 1;
    return true;
  }
  if (strcmp(token, "blend") == 0) {
    *mode_out = 2;
    return true;
  }
  if (strcmp(token, "alpha_weighted_add") == 0) {
    *mode_out = 3;
    return true;
  }
  if (strcmp(token, "mul") == 0) {
    *mode_out = 4;
    return true;
  }
  fprintf(stderr,
          "jxltran: unknown blend mode '%s' (use 0–4 or replace|add|blend|"
          "alpha_weighted_add|mul)\n",
          token);
  return false;
}

static bool LooksLikeFrameIndexColon(const char* p) {
  while (*p == ' ' || *p == '\t') ++p;
  if (*p == '\0') return false;
  if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
  char* end = nullptr;
  (void)strtoul(p, &end, 10);
  return end != nullptr && end > p && *end == ':';
}

static bool ParseBlendBoolVal(const std::string& val, bool* out) {
  if (val == "0" || val == "false" || val == "no") {
    *out = false;
    return true;
  }
  if (val == "1" || val == "true" || val == "yes") {
    *out = true;
    return true;
  }
  return false;
}

static bool ApplyBlendOverrideKeyVal(jxltran::FrameBlendOverride* o,
                                     const std::string& key,
                                     const std::string& val) {
  if (key == "alpha") {
    char* e = nullptr;
    unsigned long v = strtoul(val.c_str(), &e, 10);
    if (e != val.c_str() + val.size()) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: alpha= expects a non-negative "
              "integer, got '%s'\n",
              val.c_str());
      return false;
    }
    if (v > static_cast<unsigned long>(UINT32_MAX)) return false;
    o->set_alpha_channel = true;
    o->alpha_channel = static_cast<uint32_t>(v);
    return true;
  }
  if (key == "clamp") {
    bool b = false;
    if (!ParseBlendBoolVal(val, &b)) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: clamp= expects 0|1|true|false|"
              "yes|no, got '%s'\n",
              val.c_str());
      return false;
    }
    o->set_clamp = true;
    o->clamp = b;
    return true;
  }
  if (key == "source") {
    char* e = nullptr;
    unsigned long v = strtoul(val.c_str(), &e, 10);
    if (e != val.c_str() + val.size()) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: source= expects an integer, got '%s'\n",
              val.c_str());
      return false;
    }
    if (v > static_cast<unsigned long>(UINT32_MAX)) return false;
    o->set_source = true;
    o->source = static_cast<uint32_t>(v);
    return true;
  }
  if (key == "target" || key == "save_as_reference") {
    char* e = nullptr;
    unsigned long v = strtoul(val.c_str(), &e, 10);
    if (e != val.c_str() + val.size()) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: target= expects an integer 0–3, "
              "got '%s'\n",
              val.c_str());
      return false;
    }
    if (v > 3u) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: target= must be in range 0–3\n");
      return false;
    }
    o->set_save_as_reference = true;
    o->save_as_reference = static_cast<uint32_t>(v);
    return true;
  }
  fprintf(stderr,
          "jxltran: --set-frame-blends: unknown field '%s' (use alpha=, "
          "clamp=, source=, target=)\n",
          key.c_str());
  return false;
}

static bool ParseSetFrameTypesArg(const char* s, SetFrameTypesArg* out) {
  out->set = true;
  out->pairs.clear();
  if (s == nullptr || s[0] == '\0') {
    fprintf(stderr,
            "jxltran: --set-frame-types expects INDEX:TYPE pairs "
            "(comma-separated); TYPE is regular, ref_only, or skip_prog\n");
    return false;
  }
  const char* p = s;
  while (*p != '\0') {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    char* end = nullptr;
    unsigned long fi = strtoul(p, &end, 10);
    if (end == p) {
      fprintf(stderr,
              "jxltran: --set-frame-types: expected frame index near '%s'\n", p);
      return false;
    }
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != ':') {
      fprintf(stderr,
              "jxltran: --set-frame-types: expected ':' after frame index near "
              "'%s'\n", p);
      return false;
    }
    ++p;
    while (*p == ' ' || *p == '\t') ++p;
    uint32_t new_type;
    // A slug ends at end-of-string, the next pair, or a ':' field suffix.
    const auto slug_is = [&](const char* name, size_t n) {
      return strncmp(p, name, n) == 0 &&
             (p[n] == '\0' || p[n] == ',' || p[n] == ':');
    };
    if (slug_is("regular", 7)) {
      new_type = jxltran::kFrameTypeRegular;
      p += 7;
    } else if (slug_is("ref_only", 8)) {
      new_type = jxltran::kFrameTypeReferenceOnly;
      p += 8;
    } else if (slug_is("skip_prog", 9)) {
      new_type = jxltran::kFrameTypeSkipProgressive;
      p += 9;
    } else if (slug_is("lf", 2)) {
      fprintf(stderr,
              "jxltran: --set-frame-types: 'lf' conversions are not supported "
              "(different TOC structure)\n");
      return false;
    } else {
      fprintf(stderr,
              "jxltran: --set-frame-types: unknown type near '%s' "
              "(use regular, ref_only, or skip_prog)\n", p);
      return false;
    }
    jxltran::FrameTypeChange ch;
    ch.frame_index = static_cast<size_t>(fi);
    ch.new_type = new_type;
    // Optional ":key=value" header fields (emitted by undo commands).
    while (*p == ':') {
      ++p;
      const char* kb = p;
      while (*p != '\0' && *p != '=' && *p != ',' && *p != ':') ++p;
      const std::string key(kb, static_cast<size_t>(p - kb));
      if (*p != '=') {
        fprintf(stderr,
                "jxltran: --set-frame-types: expected KEY=VALUE after ':' "
                "near '%s'\n",
                kb);
        return false;
      }
      ++p;
      char* vend = nullptr;
      const long long v = strtoll(p, &vend, 10);
      if (vend == p) {
        fprintf(stderr,
                "jxltran: --set-frame-types: %s= expects an integer\n",
                key.c_str());
        return false;
      }
      p = vend;
      if (key == "last") {
        ch.has_is_last = true;
        ch.is_last = (v != 0);
      } else if (key == "sbct") {
        ch.has_save_before_ct = true;
        ch.save_before_ct = (v != 0);
      } else if (key == "blend") {
        ch.has_blend_mode = true;
        ch.blend_mode = static_cast<uint32_t>(v);
      } else if (key == "src") {
        ch.has_blend_source = true;
        ch.blend_source = static_cast<uint32_t>(v);
      } else if (key == "alpha") {
        ch.has_alpha_channel = true;
        ch.alpha_channel = static_cast<uint32_t>(v);
      } else if (key == "clamp") {
        ch.has_clamp = true;
        ch.clamp = (v != 0);
      } else if (key == "dur") {
        ch.has_duration = true;
        ch.duration = static_cast<uint32_t>(v);
      } else if (key == "x0") {
        ch.has_origin = true;
        ch.x0 = static_cast<int32_t>(v);
      } else if (key == "y0") {
        ch.has_origin = true;
        ch.y0 = static_cast<int32_t>(v);
      } else {
        fprintf(stderr,
                "jxltran: --set-frame-types: unknown field '%s' (use last, "
                "sbct, blend, src, alpha, clamp, dur, x0, y0)\n",
                key.c_str());
        return false;
      }
    }
    out->pairs.push_back(ch);
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == ',') ++p;
  }
  if (out->pairs.empty()) {
    fprintf(stderr, "jxltran: --set-frame-types needs at least one entry\n");
    return false;
  }
  return true;
}

static bool ParseSetFrameBlendsArg(const char* s, SetFrameBlendsArg* out) {
  out->set = true;
  out->overrides.clear();
  if (s == nullptr || s[0] == '\0') {
    fprintf(stderr,
            "jxltran: --set-frame-blends expects INDEX:MODE[,FIELD=VAL...] "
            "entries\n"
            "    (comma-separated frames; optional alpha=, clamp=, source=, "
            "target= per frame)\n");
    return false;
  }
  const char* p = s;
  while (*p != '\0') {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;

    jxltran::FrameBlendOverride o{};
    char* end = nullptr;
    unsigned long fi = strtoul(p, &end, 10);
    if (end == p) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: expected frame index near '%s'\n", p);
      return false;
    }
    if (fi > static_cast<unsigned long>(
            (std::numeric_limits<size_t>::max)())) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: frame index out of range near '%s'\n",
              p);
      return false;
    }
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != ':') {
      fprintf(stderr,
              "jxltran: --set-frame-blends: expected ':' after frame index near "
              "'%s'\n",
              p);
      return false;
    }
    ++p;
    while (*p == ' ' || *p == '\t') ++p;
    const char* mode_start = p;
    while (*p != '\0') {
      if (*p == ',') {
        if (LooksLikeFrameIndexColon(p + 1)) break;
        break;
      }
      if (*p == ' ' || *p == '\t') break;
      ++p;
    }
    if (p == mode_start) {
      fprintf(stderr,
              "jxltran: --set-frame-blends: missing blend mode after ':'\n");
      return false;
    }
    std::string mode_token(mode_start, p);
    if (!ParseBlendModeToken(mode_token.c_str(), &o.mode)) return false;
    o.frame_index = static_cast<size_t>(fi);

    bool done_frame = false;
    while (!done_frame) {
      while (*p == ' ' || *p == '\t') ++p;
      if (*p == '\0') {
        out->overrides.push_back(o);
        done_frame = true;
        break;
      }
      if (*p == ',') {
        if (LooksLikeFrameIndexColon(p + 1)) {
          ++p;
          out->overrides.push_back(o);
          done_frame = true;
          break;
        }
        ++p;
        continue;
      }
      if (LooksLikeFrameIndexColon(p)) {
        out->overrides.push_back(o);
        done_frame = true;
        break;
      }

      const char* key_start = p;
      while (*p != '\0' && *p != '=' && *p != ',' && *p != ' ' && *p != '\t') {
        ++p;
      }
      if (*p != '=') {
        fprintf(stderr,
                "jxltran: --set-frame-blends: expected key=value near '%s'\n",
                key_start);
        return false;
      }
      std::string key(key_start, p);
      ++p;
      const char* val_start = p;
      while (*p != '\0' && *p != ',' && *p != ' ' && *p != '\t') ++p;
      if (p == val_start) {
        fprintf(stderr,
                "jxltran: --set-frame-blends: empty value for key '%s'\n",
                key.c_str());
        return false;
      }
      std::string val(val_start, p);
      if (!ApplyBlendOverrideKeyVal(&o, key, val)) return false;
    }
  }
  if (out->overrides.empty()) {
    fprintf(stderr, "jxltran: --set-frame-blends needs at least one entry\n");
    return false;
  }
  return true;
}

static bool ParseSetFrameDurationsArg(const char* s, SetFrameDurationsArg* out) {
  out->set = true;
  out->pairs.clear();
  if (s == nullptr || s[0] == '\0') {
    fprintf(stderr,
            "jxltran: --set-frame-durations expects INDEX:TICKS pairs "
            "(comma-separated)\n");
    return false;
  }
  const char* p = s;
  while (*p != '\0') {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    char* end = nullptr;
    unsigned long fi = strtoul(p, &end, 10);
    if (end == p) {
      fprintf(stderr,
              "jxltran: --set-frame-durations: expected frame index near '%s'\n",
              p);
      return false;
    }
    if (fi > static_cast<unsigned long>(
            (std::numeric_limits<size_t>::max)())) {
      fprintf(stderr,
              "jxltran: --set-frame-durations: frame index out of range near "
              "'%s'\n",
              p);
      return false;
    }
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != ':') {
      fprintf(stderr,
              "jxltran: --set-frame-durations: expected ':' after frame index "
              "near '%s'\n",
              p);
      return false;
    }
    ++p;
    while (*p == ' ' || *p == '\t') ++p;
    unsigned long ticks = strtoul(p, &end, 10);
    if (end == p) {
      fprintf(stderr,
              "jxltran: --set-frame-durations: missing tick count after ':'\n");
      return false;
    }
    if (ticks > static_cast<unsigned long>(UINT32_MAX)) {
      fprintf(stderr,
              "jxltran: --set-frame-durations: duration out of uint32 range\n");
      return false;
    }
    if (*end != '\0' && *end != ',' && *end != ' ' && *end != '\t') {
      fprintf(stderr,
              "jxltran: --set-frame-durations: invalid duration near '%s'\n",
              end);
      return false;
    }
    out->pairs.emplace_back(static_cast<size_t>(fi), static_cast<uint32_t>(ticks));
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == ',') {
      ++p;
      continue;
    }
    if (*p == '\0') break;
    fprintf(stderr,
            "jxltran: --set-frame-durations: expected end or ',' before '%s'\n",
            p);
    return false;
  }
  if (out->pairs.empty()) {
    fprintf(stderr, "jxltran: --set-frame-durations needs at least one pair\n");
    return false;
  }
  return true;
}

static bool ParseSetFrameRegionsArg(const char* s, SetFrameRegionsArg* out) {
  out->set = true;
  out->pairs.clear();
  if (s == nullptr || s[0] == '\0') {
    fprintf(stderr,
            "jxltran: --set-frame-region expects INDEX:WxH+X+Y (comma-separated "
            "entries allowed)\n");
    return false;
  }
  const char* p = s;
  while (*p != '\0') {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    char* end = nullptr;
    unsigned long fi = strtoul(p, &end, 10);
    if (end == p) {
      fprintf(stderr,
              "jxltran: --set-frame-region: expected frame index near '%s'\n",
              p);
      return false;
    }
    if (fi > static_cast<unsigned long>(
            (std::numeric_limits<size_t>::max)())) {
      fprintf(stderr,
              "jxltran: --set-frame-region: frame index out of range near '%s'\n",
              p);
      return false;
    }
    p = end;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != ':') {
      fprintf(stderr,
              "jxltran: --set-frame-region: expected ':' after frame index near "
              "'%s'\n",
              p);
      return false;
    }
    ++p;
    const char* crop_start = p;
    while (*p != '\0') {
      if (*p == ',' && LooksLikeFrameIndexColon(p + 1)) {
        break;
      }
      ++p;
    }
    while (p > crop_start && (p[-1] == ' ' || p[-1] == '\t')) {
      --p;
    }
    std::string crop_str(crop_start, p);
    if (crop_str.empty()) {
      fprintf(stderr,
              "jxltran: --set-frame-region: missing WxH+X+Y after frame index\n");
      return false;
    }
    unsigned wu = 0, hu = 0;
    int consumed = 0;
    if (std::sscanf(crop_str.c_str(), "%ux%u%n", &wu, &hu, &consumed) != 2 ||
        wu == 0 || hu == 0) {
      fprintf(stderr,
              "jxltran: --set-frame-region: expected WxH or WxH with two signed "
              "offsets (e.g. 3000x2000+5-3), got '%s'\n",
              crop_str.c_str());
      return false;
    }
    const char* tail = crop_str.c_str() + consumed;
    int32_t x = 0;
    int32_t y = 0;
    if (*tail != '\0') {
      char* endx = nullptr;
      long xl = std::strtol(tail, &endx, 10);
      if (endx == tail) {
        fprintf(stderr,
                "jxltran: --set-frame-region: invalid X offset in '%s'\n",
                crop_str.c_str());
        return false;
      }
      char* endy = nullptr;
      long yl = std::strtol(endx, &endy, 10);
      if (endy == endx) {
        fprintf(stderr,
                "jxltran: --set-frame-region: expected two signed offsets after "
                "WxH in '%s'\n",
                crop_str.c_str());
        return false;
      }
      if (*endy != '\0') {
        fprintf(stderr,
                "jxltran: --set-frame-region: trailing garbage after offsets in "
                "'%s'\n",
                crop_str.c_str());
        return false;
      }
      if (xl < INT32_MIN || xl > INT32_MAX || yl < INT32_MIN ||
          yl > INT32_MAX) {
        fprintf(stderr,
                "jxltran: --set-frame-region: offsets out of range in '%s'\n",
                crop_str.c_str());
        return false;
      }
      x = static_cast<int32_t>(xl);
      y = static_cast<int32_t>(yl);
    }
    CropArg cr;
    cr.set = true;
    cr.w = wu;
    cr.h = hu;
    cr.x = x;
    cr.y = y;
    out->pairs.emplace_back(static_cast<size_t>(fi), cr);
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    if (*p == ',') {
      ++p;
      continue;
    }
    fprintf(stderr,
            "jxltran: --set-frame-region: expected end or ',' before '%s'\n",
            p);
    return false;
  }
  if (out->pairs.empty()) {
    fprintf(stderr, "jxltran: --set-frame-region needs at least one entry\n");
    return false;
  }
  return true;
}

static bool ParseGroupOrder(const char* s, jxltran::TocGroupOrderCli* out) {
  if (strcmp(s, "keep") == 0) {
    *out = jxltran::TocGroupOrderCli::kKeep;
    return true;
  }
  if (strcmp(s, "0") == 0) {
    *out = jxltran::TocGroupOrderCli::kCanonical;
    return true;
  }
  if (strcmp(s, "1") == 0) {
    *out = jxltran::TocGroupOrderCli::kCenterFirst;
    return true;
  }
  if (strcmp(s, "progressive") == 0) {
    *out = jxltran::TocGroupOrderCli::kProgressive;
    return true;
  }
  if (strcmp(s, "custom") == 0) {
    *out = jxltran::TocGroupOrderCli::kCustom;
    return true;
  }
  fprintf(stderr,
          "jxltran: --group_order expects keep|0|1|progressive|custom, got "
          "'%s'\n",
          s);
  return false;
}

struct GroupOrderListArg {
  bool set = false;
  std::vector<size_t> groups;
};

static bool ParseGroupOrderList(const char* s, GroupOrderListArg* out) {
  out->set = true;
  out->groups.clear();
  const char* p = s;
  while (p != nullptr && *p != '\0') {
    while (*p == ' ' || *p == ',') ++p;
    if (*p == '\0') break;
    char* end = nullptr;
    const unsigned long long v = strtoull(p, &end, 10);
    if (end == p || *p == '-') {
      fprintf(stderr,
              "jxltran: --group_order_list expects comma-separated AC group "
              "indices, got '%s'\n",
              s);
      return false;
    }
    out->groups.push_back(static_cast<size_t>(v));
    p = end;
  }
  if (out->groups.empty()) {
    fprintf(stderr, "jxltran: --group_order_list is empty\n");
    return false;
  }
  return true;
}

static bool ParseCenterI64(const char* s, int64_t* out) {
  char* end = nullptr;
  const long long v = strtoll(s, &end, 10);
  if (end == s || *end != '\0') {
    fprintf(stderr, "jxltran: expected integer, got '%s'\n", s);
    return false;
  }
  *out = static_cast<int64_t>(v);
  return true;
}

static bool AppendSetExtraChannelSpec(const char* s,
                                      std::vector<std::string>* out) {
  if (s == nullptr || s[0] == '\0') {
    fprintf(stderr,
            "jxltran: --set-extra-channel expects INDEX:key=value,... (see "
            "--help)\n");
    return false;
  }
  out->push_back(s);
  return true;
}

static bool ExtraChannelTypeFromSlug(const char* slug,
                                     jxltran::ExtraChannelType* out) {
  if (strcasecmp(slug, "alpha") == 0) {
    *out = jxltran::ExtraChannelType::kAlpha;
    return true;
  }
  if (strcasecmp(slug, "depth") == 0) {
    *out = jxltran::ExtraChannelType::kDepth;
    return true;
  }
  if (strcasecmp(slug, "spot") == 0) {
    *out = jxltran::ExtraChannelType::kSpotColour;
    return true;
  }
  if (strcasecmp(slug, "selection") == 0) {
    *out = jxltran::ExtraChannelType::kSelectionMask;
    return true;
  }
  if (strcasecmp(slug, "black") == 0) {
    *out = jxltran::ExtraChannelType::kBlack;
    return true;
  }
  if (strcasecmp(slug, "cfa") == 0) {
    *out = jxltran::ExtraChannelType::kCFA;
    return true;
  }
  if (strcasecmp(slug, "thermal") == 0) {
    *out = jxltran::ExtraChannelType::kThermal;
    return true;
  }
  if (strcasecmp(slug, "optional") == 0) {
    *out = jxltran::ExtraChannelType::kOptional;
    return true;
  }
  if (strcasecmp(slug, "nonoptional") == 0) {
    *out = jxltran::ExtraChannelType::kNonOptional;
    return true;
  }
  fprintf(stderr,
          "jxltran: --set-extra-channel: unknown type '%s' (use alpha, depth, "
          "spot, selection, black, cfa, thermal, optional, nonoptional)\n",
          slug);
  return false;
}

static bool ParseOneExtraChannelPatch(const char* spec,
                                      jxltran::ExtraChannelHeaderPatch* p) {
  *p = jxltran::ExtraChannelHeaderPatch{};
  const char* colon = std::strchr(spec, ':');
  if (colon == nullptr) {
    fprintf(stderr,
            "jxltran: --set-extra-channel: expected INDEX:key=value,... got "
            "'%s'\n",
            spec);
    return false;
  }
  char* end = nullptr;
  unsigned long idx = std::strtoul(spec, &end, 10);
  if (end != colon) {
    fprintf(stderr,
            "jxltran: --set-extra-channel: bad channel index before ':' in "
            "'%s'\n",
            spec);
    return false;
  }
  if (idx > static_cast<unsigned long>((std::numeric_limits<size_t>::max)())) {
    fprintf(stderr, "jxltran: --set-extra-channel: index out of range\n");
    return false;
  }
  p->index = static_cast<size_t>(idx);
  const char* q = colon + 1;
  while (*q != '\0') {
    while (*q == ' ' || *q == '\t' || *q == ',') ++q;
    if (*q == '\0') break;
    const char* eq = std::strchr(q, '=');
    if (eq == nullptr) {
      fprintf(stderr,
              "jxltran: --set-extra-channel: expected key=value in '%s'\n", spec);
      return false;
    }
    std::string key(q, eq);
    while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) {
      key.pop_back();
    }
    const char* val = eq + 1;
    const char* val_end = val;
    while (*val_end != '\0' && *val_end != ',') ++val_end;
    std::string v(val, val_end);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) {
      v.pop_back();
    }
    while (!v.empty() && (v[0] == ' ' || v[0] == '\t')) {
      v.erase(v.begin());
    }
    q = val_end;
    if (strcasecmp(key.c_str(), "dim_shift") == 0) {
      fprintf(stderr,
              "jxltran: --set-extra-channel: dim_shift cannot be changed "
              "(per-channel subsampling is fixed in the codestream)\n");
      return false;
    }
    if (strcasecmp(key.c_str(), "d_alpha") == 0) {
      if (v != "0" && v != "1") {
        fprintf(stderr,
                "jxltran: --set-extra-channel: d_alpha must be 0 or 1\n");
        return false;
      }
      p->set_d_alpha = true;
      p->d_alpha = (v == "1");
      continue;
    }
    if (strcasecmp(key.c_str(), "type") == 0) {
      jxltran::ExtraChannelType t;
      if (!ExtraChannelTypeFromSlug(v.c_str(), &t)) return false;
      p->set_type = true;
      p->type = t;
      continue;
    }
    if (strcasecmp(key.c_str(), "bits") == 0) {
      char* ve = nullptr;
      unsigned long b = std::strtoul(v.c_str(), &ve, 10);
      if (ve == v.c_str() || *ve != '\0' || b > 32u) {
        fprintf(stderr,
                "jxltran: --set-extra-channel: bits= expects integer 1..32\n");
        return false;
      }
      p->set_ec_bits_per_sample = true;
      p->bit_depth.bits_per_sample = static_cast<uint32_t>(b);
      continue;
    }
    if (strcasecmp(key.c_str(), "float") == 0) {
      if (v != "0" && v != "1") {
        fprintf(stderr,
                "jxltran: --set-extra-channel: float= must be 0 or 1\n");
        return false;
      }
      p->set_ec_float_sample = true;
      p->bit_depth.float_sample = (v == "1");
      continue;
    }
    if (strcasecmp(key.c_str(), "exp") == 0) {
      char* ve = nullptr;
      unsigned long e = std::strtoul(v.c_str(), &ve, 10);
      if (ve == v.c_str() || *ve != '\0' || e > 15u) {
        fprintf(stderr,
                "jxltran: --set-extra-channel: exp= expects small integer "
                "(float exponent bits)\n");
        return false;
      }
      p->set_ec_exp_bits = true;
      p->bit_depth.exp_bits = static_cast<uint32_t>(e);
      continue;
    }
    if (strcasecmp(key.c_str(), "assoc") == 0 ||
        strcasecmp(key.c_str(), "alpha_associated") == 0) {
      if (v != "0" && v != "1") {
        fprintf(stderr,
                "jxltran: --set-extra-channel: assoc= must be 0 or 1\n");
        return false;
      }
      p->set_alpha_associated = true;
      p->alpha_associated = (v == "1");
      continue;
    }
    if (strcasecmp(key.c_str(), "name_hex") == 0) {
      if ((v.size() % 2) != 0) {
        fprintf(stderr,
                "jxltran: --set-extra-channel: name_hex must have even length\n");
        return false;
      }
      p->set_name = true;
      p->name.clear();
      for (size_t i = 0; i < v.size(); i += 2) {
        const int hi = HexNibbleForFrameName(v[i]);
        const int lo = HexNibbleForFrameName(v[i + 1]);
        if (hi < 0 || lo < 0) {
          fprintf(stderr,
                  "jxltran: --set-extra-channel: invalid hex in name_hex\n");
          return false;
        }
        p->name.push_back(static_cast<uint8_t>((hi << 4) | lo));
      }
      continue;
    }
    if (strcasecmp(key.c_str(), "cfa") == 0) {
      char* ve = nullptr;
      unsigned long c = std::strtoul(v.c_str(), &ve, 10);
      if (ve == v.c_str() || *ve != '\0' || c == 0ul) {
        fprintf(stderr, "jxltran: --set-extra-channel: cfa= expects uint >= 1\n");
        return false;
      }
      p->set_cfa_channel = true;
      p->cfa_channel = static_cast<uint32_t>(c);
      continue;
    }
    if (strcasecmp(key.c_str(), "spot_r") == 0) {
      char* ve = nullptr;
      const double d = std::strtod(v.c_str(), &ve);
      if (ve == v.c_str() || *ve != '\0' || !std::isfinite(d)) {
        fprintf(stderr,
                "jxltran: --set-extra-channel: spot_r= expects a finite float\n");
        return false;
      }
      p->set_spot_r = true;
      p->spot_r = static_cast<float>(d);
      continue;
    }
    if (strcasecmp(key.c_str(), "spot_g") == 0) {
      char* ve = nullptr;
      const double d = std::strtod(v.c_str(), &ve);
      if (ve == v.c_str() || *ve != '\0' || !std::isfinite(d)) {
        fprintf(stderr,
                "jxltran: --set-extra-channel: spot_g= expects a finite float\n");
        return false;
      }
      p->set_spot_g = true;
      p->spot_g = static_cast<float>(d);
      continue;
    }
    if (strcasecmp(key.c_str(), "spot_b") == 0) {
      char* ve = nullptr;
      const double d = std::strtod(v.c_str(), &ve);
      if (ve == v.c_str() || *ve != '\0' || !std::isfinite(d)) {
        fprintf(stderr,
                "jxltran: --set-extra-channel: spot_b= expects a finite float\n");
        return false;
      }
      p->set_spot_b = true;
      p->spot_b = static_cast<float>(d);
      continue;
    }
    if (strcasecmp(key.c_str(), "spot_solidity") == 0 ||
        strcasecmp(key.c_str(), "spot_a") == 0) {
      char* ve = nullptr;
      const double d = std::strtod(v.c_str(), &ve);
      if (ve == v.c_str() || *ve != '\0' || !std::isfinite(d)) {
        fprintf(stderr,
                "jxltran: --set-extra-channel: %s= expects a finite float\n",
                key.c_str());
        return false;
      }
      p->set_spot_solidity = true;
      p->spot_solidity = static_cast<float>(d);
      continue;
    }
    fprintf(stderr,
            "jxltran: --set-extra-channel: unknown key '%s' (keys: d_alpha, "
            "type, bits, float, exp, assoc, name_hex, cfa, spot_r, spot_g, "
            "spot_b, spot_solidity)\n",
            key.c_str());
    return false;
  }
  return true;
}

struct Args {
  const char* file_in = nullptr;
  const char* file_out = nullptr;
  bool info = false;
  bool info_structure = false;
  ContainerOpt container = ContainerOpt::kAsIs;
  JxlpOpt jxlp = JxlpOpt::kAsIs;
  uint32_t strip = 0;
  BoxOrderArg box_order;
  BrobArg brob;
  uint32_t set_orientation = 0;      // 0 = no change; 1-8 = new orientation
  uint32_t rel_orientation = 0;    // 0 = no change; 1-8 = compose after current
  uint32_t set_bits_per_sample = 0;  // 0 = no change
  MainFloatArg main_float;
  MainExpArg main_exp;
  NumLoopsArg num_loops;
  TpsArg tps;
  IntensityTargetArg intensity_target;
  std::vector<std::string> set_extra_channel_specs;
  OpsinFloatOpt opsin_exposure;
  OpsinFloatOpt opsin_temperature;
  OpsinFloatOpt opsin_tint;
  OpsinFloatOpt opsin_hue;
  OpsinFloatOpt opsin_bias_x;
  OpsinFloatOpt opsin_bias_y;
  OpsinFloatOpt opsin_bias_b;
  OpsinFloatOpt opsin_quant_bias_0;
  OpsinFloatOpt opsin_quant_bias_1;
  OpsinFloatOpt opsin_quant_bias_2;
  OpsinFloatOpt opsin_quant_bias_3;
  bool opsin_inverse = false;
  CropArg crop;
  FramesArg frames;
  KeepFramesArg keep_frames;
  bool keep_listed_frames = false;
  SetFrameBlendsArg set_frame_blends;
  SetFrameDurationsArg set_frame_durations;
  SetFrameNamesArg set_frame_names;
  SetFrameTypesArg set_frame_types;
  SetFrameRegionsArg set_frame_regions;
  jxltran::TocGroupOrderCli group_order = jxltran::TocGroupOrderCli::kKeep;
  GroupOrderListArg group_order_list;
  int64_t center_x = -1;
  int64_t center_y = -1;
  PhotonIsoArg photon_iso;
  const char* photon_weights = nullptr;
  LfDcQuantMulArg lf_dc_quant_mul;
  SetLfDcQuantArg set_lf_dc_quant;
  LfGlobalScaleArg lf_global_scale;
  SaturationArg saturation;
  SaturationMethod saturation_method = SaturationMethod::kAuto;
  SetQmScaleArg set_qm_scale;
  SetLfChanCorrArg set_lf_chan_corr;
  EpfItersArg epf_iters;
  LfSmoothingArg lf_smoothing;
  LoopFilterArg loop_filter;
  EpfAmpScaleArg epf_amp_scale;
  EpfUniformArg epf_uniform;
  const char* gab_blur = nullptr;
  const char* gab_sharpen = nullptr;
  const char* gab_weights = nullptr;
  const char* extract_icc = nullptr;
  const char* extract_exif = nullptr;
  const char* extract_xmp = nullptr;
  const char* extract_jumbf = nullptr;
  const char* extract_splines = nullptr;
  const char* set_splines_from = nullptr;
  const char* set_opsin = nullptr;
  FramesArg clear_splines_frames;
  LfChunk0TailTrimArg lf_chunk0_tail_trim;
  SplineBitsArg set_spline_bits;
  SplineBitsArg toc_permutation;
  LfGlobalScaleUnpadArg lf_global_scale_unpad;
  const char* set_exif = nullptr;
  const char* set_xmp = nullptr;
  const char* set_jumbf = nullptr;
  bool verbose = false;
  bool check_reversible = false;
  const char* append_jxl = nullptr;
  bool append_jxl_skip_compat_check = false;
  bool append_dummy_tail = false;

  int GabOptionCount() const {
    return (gab_blur != nullptr) + (gab_sharpen != nullptr) +
           (gab_weights != nullptr);
  }

  bool NeedsHeaderMod() const {
    return set_orientation != 0 || rel_orientation != 0 ||
           set_bits_per_sample != 0 || main_float.set || main_exp.set ||
           num_loops.set || tps.set ||
           intensity_target.set || !set_extra_channel_specs.empty();
  }

  bool NeedsOpsinSliderArgs() const {
    return opsin_exposure.set || opsin_temperature.set || opsin_tint.set ||
           opsin_hue.set;
  }

  bool NeedsOpsinAdjust() const {
    return NeedsOpsinSliderArgs() || opsin_bias_x.set || opsin_bias_y.set ||
           opsin_bias_b.set || opsin_quant_bias_0.set || opsin_quant_bias_1.set ||
           opsin_quant_bias_2.set || opsin_quant_bias_3.set;
  }

  bool NeedsPhotonNoiseIso() const { return photon_iso.set; }

  bool NeedsPhotonNoiseWeights() const { return photon_weights != nullptr; }

  bool NeedsPhotonNoiseAny() const {
    return NeedsPhotonNoiseIso() || NeedsPhotonNoiseWeights();
  }

  bool NeedsLfDcQuantMul() const { return lf_dc_quant_mul.set; }
  bool NeedsSetLfDcQuant() const { return set_lf_dc_quant.set; }

  bool NeedsLfGlobalScale() const { return lf_global_scale.set; }
  bool NeedsSaturation() const { return saturation.set; }
  bool NeedsSetQmScale() const { return set_qm_scale.set; }
  bool NeedsSetLfChanCorr() const { return set_lf_chan_corr.set; }
  // Any edit of the LF-global quantizer region or what travels with it.
  bool NeedsLfQuantRegionEdit() const {
    return NeedsLfGlobalScale() || NeedsSaturation() || NeedsSetQmScale() ||
           NeedsSetLfChanCorr();
  }

  bool NeedsEpfIters() const { return epf_iters.set; }
  bool NeedsLfSmoothing() const { return lf_smoothing.set; }
  bool NeedsLoopFilter() const { return loop_filter.set; }

  bool NeedsEpfAmpScale() const { return epf_amp_scale.set; }

  bool NeedsEpfUniformity() const { return epf_uniform.set; }

  bool NeedsSplinesSet() const { return set_splines_from != nullptr; }
  bool NeedsSetOpsin() const { return set_opsin != nullptr; }

  bool NeedsClearSplinesFrames() const { return clear_splines_frames.set; }

  bool NeedsLfGlobalChunk0TailTrim() const { return lf_chunk0_tail_trim.set; }
  bool NeedsSetSplineBits() const { return set_spline_bits.set; }
  bool NeedsTocPermutation() const { return toc_permutation.set; }

  bool NeedsKeepListedFrames() const { return keep_listed_frames; }

  bool NeedsSetFrameBlends() const { return set_frame_blends.set; }

  bool NeedsSetFrameDurations() const { return set_frame_durations.set; }

  bool NeedsSetFrameNames() const { return set_frame_names.set; }

  bool NeedsSetFrameTypes() const { return set_frame_types.set; }

  bool NeedsSetFrameRegions() const { return set_frame_regions.set; }

  void AddCommandLineOptions(jpegxl::tools::CommandLineParser* cmdline) {
    cmdline->AddPositionalOption("INPUT", /*required=*/true,
                                 "The JPEG XL input file.", &file_in);
    cmdline->AddPositionalOption(
        "OUTPUT", /*required=*/false,
        "The JPEG XL output file (omit with --info, --info-structure, "
        "--extract-*, and other read-only modes).",
        &file_out);
    cmdline->AddHelpText("\nInspect and extract (no OUTPUT file):", 0);
    cmdline->AddOptionFlag(
        '\0', "info",
        "Print oriented display dimensions, animation flag, and one "
        "frame_region line per frame (WxH+X+Y in display space, same "
        "orientation as dimensions), then exit. No OUTPUT file; cannot be "
        "combined with transform or remux options.",
        &info, &jpegxl::tools::SetBooleanTrue);
    cmdline->AddOptionFlag(
        '\0', "info-structure",
        "Print one JSON object with BMFF box byte spans, codestream fragment "
        "mapping, and per-frame header / TOC / body / TOC-section layout "
        "(codestream byte offsets), then exit. No OUTPUT file; same "
        "combination rules as --info (cannot be combined with --info).",
        &info_structure, &jpegxl::tools::SetBooleanTrue);
    cmdline->AddOptionValue(
        '\0', "extract-icc", "FILE",
        "Write the codestream-embedded ICC profile to FILE (when present) and "
        "exit. No OUTPUT file; same combination rules as --info (only "
        "optional -v/--verbose).",
        &extract_icc, StoreExtractIccPath);
    cmdline->AddOptionValue(
        '\0', "extract-exif", "FILE",
        "Write the first Exif box payload to FILE (raw TIFF Exif block) and "
        "exit.\n"
        "brob-wrapped Exif is decompressed when jxltran is built with brotli. "
        "No\n"
        "OUTPUT file; same combination rules as --extract-icc.",
        &extract_exif, StoreExtractIccPath);
    cmdline->AddOptionValue(
        '\0', "extract-xmp", "FILE",
        "Write the first XMP metadata box (type xml ) payload to FILE and "
        "exit.\n"
        "brob-wrapped XMP is decompressed when built with brotli. No OUTPUT; "
        "same\n"
        "rules as --extract-icc.",
        &extract_xmp, StoreExtractIccPath);
    cmdline->AddOptionValue(
        '\0', "extract-jumbf", "FILE",
        "Write the first JUMBF box (type jumb) payload to FILE and exit.\n"
        "brob-wrapped JUMBF is decompressed when built with brotli. No OUTPUT; "
        "same\n"
        "rules as --extract-icc.",
        &extract_jumbf, StoreExtractIccPath);
    cmdline->AddOptionValue(
        '\0', "extract-splines", "FILE",
        "Write LF-global spline geometry and quantized coefficients as text "
        "and exit.\n"
        "Format matches --set-splines-from. Optional --frames selects codestream "
        "frames.\n"
        "No OUTPUT; same combination rules as --extract-icc.",
        &extract_splines, StoreExtractIccPath);
    cmdline->AddHelpText("\nContainer and metadata boxes:", 0);
    cmdline->AddOptionValue(
        '\0', "container", "keep|no|yes|if-needed",
        "Container output mode (default: keep).\n"
        "    keep      : preserve input format (container or bare "
        "codestream).\n"
        "    no        : output only the bare codestream. Drops the ISOBMFF\n"
        "                wrapper and all metadata boxes (Exif, XMP, JUMBF, "
        "…).\n"
        "                Multiple jxlp payloads are concatenated in counter\n"
        "                order, producing the same codestream bytes as after\n"
        "                --jxlp merge (merge is implied; --jxlp is ignored "
        "for\n"
        "                bare output).\n"
        "    yes       : always wrap in a container.\n"
        "    if-needed : use container only when metadata boxes are present.",
        &container, ParseContainerOpt);
    cmdline->AddOptionValue(
        '\0', "jxlp", "keep|sort|merge",
        "jxlp box handling when the output is a container (default: keep).\n"
        "    keep  : keep jxlp boxes unchanged in the written container.\n"
        "    sort  : reorder jxlp boxes by counter (normalize OOO delivery).\n"
        "    merge : sort and merge all jxlp into a single jxlc box.",
        &jxlp, ParseJxlpOpt);
    cmdline->AddOptionValue(
        '\0', "strip", "exif|xmp|jumbf|jbrd|all[,...]",
        "Strip metadata boxes from the container (comma-separated list).\n"
        "    exif  : strip Exif boxes (and brob wrappers around them).\n"
        "    xmp   : strip XMP boxes (xml  type).\n"
        "    jumbf : strip JUMBF boxes.\n"
        "    jbrd  : strip JPEG bitstream reconstruction data.\n"
        "    all   : strip all non-structural metadata.",
        &strip, ParseStripOpt);
    cmdline->AddOptionValue(
        '\0', "box-order",
        "keep|before-codestream|after-codestream|TYPE[,TYPE...]",
        "Position of boxes in the output container (default: keep).\n"
        "    keep               : preserve input box order.\n"
        "    before-codestream  : all metadata precedes the codestream.\n"
        "    after-codestream   : all metadata follows the codestream.\n"
        "    TYPE[,TYPE...]     : explicit order (e.g. exif,jbrd,jxlc,xmp);\n"
        "                         unspecified boxes are appended at the end.\n"
        "    Known aliases: exif, xmp, jumbf, jbrd, jxlc, jxlp, jxli, jxll,\n"
        "                   brob, ftyp; or any raw 4-char box type.",
        &box_order, ParseBoxOrderOpt);
    cmdline->AddOptionValue(
        '\0', "brob", "keep|compress[:TYPE[,...]]|decompress",
        "brob (brotli-compressed box) handling (default: keep)."
#ifdef JXLTRAN_HAVE_BROTLI
        "\n"
        "    keep               : preserve brob boxes unchanged.\n"
        "    compress           : compress all eligible metadata\n"
        "                         (Exif/XMP/JUMBF) into brob format.\n"
        "    compress:TYPE[,...]: compress only the listed types,\n"
        "                         e.g. compress:xmp or compress:xmp,jumbf.\n"
        "    decompress         : decompress brob boxes to their original "
        "form.",
#else
        "\n    (brotli support not compiled in; only keep is effective)",
#endif
        &brob, ParseBrobOpt);
    cmdline->AddHelpText("\nReplace metadata from files:", 0);
    cmdline->AddOptionValue(
        '\0', "set-exif", "FILE",
        "Replace (or add) the Exif metadata box with the contents of FILE. "
        "Removes\n"
        "any existing Exif and brob-wrapped Exif boxes. Bare codestream input is "
        "wrapped\n"
        "in a minimal container.",
        &set_exif, StoreExtractIccPath);
    cmdline->AddOptionValue(
        '\0', "set-xmp", "FILE",
        "Replace (or add) the XMP box (xml ) with the contents of FILE; same "
        "semantics\n"
        "as --set-exif.",
        &set_xmp, StoreExtractIccPath);
    cmdline->AddOptionValue(
        '\0', "set-jumbf", "FILE",
        "Replace (or add) the JUMBF box (jumb) with the contents of FILE; same "
        "semantics\n"
        "as --set-exif.",
        &set_jumbf, StoreExtractIccPath);
    cmdline->AddHelpText("\nImage header:", 0);
    cmdline->AddOptionValue('\0', "set-orientation", "1..8|90|180|270",
                            "Set the orientation field in the image header.\n"
                            "Orientation values (Exif semantics):\n"
                            "  1 = normal (no transform)\n"
                            "  2 = flip horizontally\n"
                            "  3 = rotate 180 (alias: 180)\n"
                            "  4 = flip vertically\n"
                            "  5 = transpose (rotate 90 CW + flip H)\n"
                            "  6 = rotate 90 clockwise (alias: 90)\n"
                            "  7 = flip H + rotate 90 CW\n"
                            "  8 = rotate 90 counter-clockwise (alias: 270)\n"
                            "Aliases 90, 180, 270 are degrees of rotation clockwise.\n"
                            "On a recompressed JPEG (jbrd box), the Exif orientation\n"
                            "tag is updated too, so the reconstructed JPEG matches.",
                            &set_orientation, ParseOrientationOpt);
    cmdline->AddOptionValue(
        '\0', "set-orientation-relative", "1..8|90|180|270",
        "Like --set-orientation, but |delta| is composed *after* the file's\n"
        "current orientation tag (Exif semantics). Example: if the file is\n"
        "90° CCW (8) and you pass --set-orientation-relative=6 (90° CW), the\n"
        "result is identity (1). Value 1 leaves the orientation tag unchanged.\n"
        "Rotation aliases 90, 180, 270 are clockwise degrees (same as\n"
        "--set-orientation). Mutually exclusive with --set-orientation.",
        &rel_orientation, ParseOrientationOpt);
    cmdline->AddOptionValue(
        '\0', "set-bits-per-sample", "1..32",
        "Set the bits_per_sample field in the image header (1..32).\n"
        "For XYB-encoded images this is primarily a decoder output-precision\n"
        "hint and does not change compressed XYB coefficients. For non-XYB\n"
        "images it is part of the coded representation and may change decoded\n"
        "samples when altered. Combine with --set-main-float and --set-main-exp\n"
        "for float main samples.",
        &set_bits_per_sample, ParseBitsPerSampleOpt);
    cmdline->AddOptionValue(
        '\0', "set-main-float", "0|1",
        "Set the main image header float_sample flag (0 = integer, 1 = float).\n"
        "When set to 1, use --set-main-exp for exponent bits (2..8). Validates\n"
        "the resulting BitDepth bundle like extra channels.",
        &main_float, ParseMainFloatOpt);
    cmdline->AddOptionValue(
        '\0', "set-main-exp", "2..8",
        "Set exponent bits for float main image samples (only meaningful when\n"
        "float_sample is true).",
        &main_exp, ParseMainExpOpt);
    cmdline->AddOptionValue(
        '\0', "set-num-loops", "N",
        "Set the animation loop count (0 = loop forever).\n"
        "Only valid for animated images (have_animation=true).",
        &num_loops, ParseNumLoopsOpt);
    cmdline->AddOptionValue(
        '\0', "set-tps", "N[/D]|P%",
        "Set the animation ticks-per-second.\n"
        "  Absolute: N or N/D (positive integers), e.g. 24, 25, 30, 60, or\n"
        "            30000/1001 (NTSC).\n"
        "  Relative: P% scales the file's current TPS (from the image "
        "header),\n"
        "            e.g. 50% for half speed, 200% for double.\n"
        "Only valid for animated images (have_animation=true).",
        &tps, ParseTpsOpt);
    cmdline->AddOptionValue(
        '\0', "set-intensity-target", "NITS|default",
        "Set ToneMapping intensity_target (upper bound on scene intensity, in "
        "nits).\n"
        "    Pass 'default' to store the implicit default bundle (255 nits with "
        "libjxl's other tone-mapping defaults), which omits an explicit "
        "ToneMapping\n"
        "    block when the rest of the header matches. If the image header is "
        "packed\n"
        "    (all_default), jxltran expands it in memory to decoder defaults so "
        "this flag\n"
        "    can still be applied.",
        &intensity_target, ParseIntensityTargetOpt);
    cmdline->AddOptionValue(
        '\0', "set-extra-channel", "INDEX:key=val,...",
        "Edit one ImageMetadata ExtraChannelInfo bundle (JPEG XL part1 image "
        "header).\n"
        "    Format: 0-based index, then comma-separated key=value pairs. Keys: "
        "d_alpha (0|1 compact default-alpha),\n"
        "    type (alpha|depth|spot|selection|black|cfa|thermal|optional|"
        "nonoptional), bits, float (0|1), exp (float exponent bits),\n"
        "    assoc / alpha_associated (0|1), name_hex (even hex UTF-8), cfa "
        "(uint), spot_r, spot_g, spot_b, spot_solidity / spot_a.\n"
        "    num_extra and dim_shift cannot be changed. Repeat the flag for "
        "multiple channels.",
        &set_extra_channel_specs, AppendSetExtraChannelSpec);
    cmdline->AddOptionValue(
        '\0', "opsin-exposure", "EV",
        "XYB only: exposure in stops (linear RGB after XYB→RGB). Reversible via\n"
        "    a non-default OpsinInverseMatrix (CustomTransformData). Range about "
        "±10.\n"
        "    Combine with --opsin-temperature / --opsin-tint / --opsin-hue. "
        "reversible_undo\n"
        "    uses --opsin-inverse with the same magnitudes (not negated).",
        &opsin_exposure, ParseOpsinExposureOpt);
    cmdline->AddOptionValue(
        '\0', "opsin-temperature", "T",
        "XYB only: white balance warmth in arbitrary units −100..+100 (warm = "
        "positive).\n"
        "    Applied on the decoder inverse opsin matrix (like a Lightroom "
        "Temperature slider).",
        &opsin_temperature, ParseOpsinTempOpt);
    cmdline->AddOptionValue(
        '\0', "opsin-tint", "T",
        "XYB only: green vs magenta tint, −100..+100 (green = positive).",
        &opsin_tint, ParseOpsinTintOpt);
    cmdline->AddOptionValue(
        '\0', "opsin-hue", "T",
        "XYB only: HSL-like hue shift: rotate decoder linear RGB about the "
        "grey axis,\n"
        "    keeping Rec. 709 luminance (greys stay grey); −100..+100 maps to "
        "−120°..+120°.",
        &opsin_hue, ParseOpsinHueOpt);
    cmdline->AddOptionValue(
        '\0', "opsin-bias-x", "B",
        "XYB only: add a delta to the X opsin bias field (CustomTransformData; "
        "about −0.003..+0.003; small values have a large decoder effect).\n"
        "    reversible_undo emits the additive inverse (implicit-default minus "
        "stored F16) with --check_reversible.",
        &opsin_bias_x, ParseOpsinBiasXOpt);
    cmdline->AddOptionValue(
        '\0', "opsin-bias-y", "D",
        "XYB only: add a delta to the Y opsin bias field (about −0.003..+0.003).",
        &opsin_bias_y, ParseOpsinBiasYOpt);
    cmdline->AddOptionValue(
        '\0', "opsin-bias-b", "D",
        "XYB only: add a delta to the B opsin bias field (about −0.03..+0.03).",
        &opsin_bias_b, ParseOpsinBiasBOpt);
    cmdline->AddOptionValue(
        '\0', "opsin-quant-bias-0", "D",
        "XYB only: add a delta to quant_biases[0] (about −2..+2).",
        &opsin_quant_bias_0, ParseOpsinQuantBias0Opt);
    cmdline->AddOptionValue(
        '\0', "opsin-quant-bias-1", "D",
        "XYB only: add a delta to quant_biases[1] (about −2..+2).",
        &opsin_quant_bias_1, ParseOpsinQuantBias1Opt);
    cmdline->AddOptionValue(
        '\0', "opsin-quant-bias-2", "D",
        "XYB only: add a delta to quant_biases[2] (about −2..+2).",
        &opsin_quant_bias_2, ParseOpsinQuantBias2Opt);
    cmdline->AddOptionValue(
        '\0', "opsin-quant-bias-3", "D",
        "XYB only: add a delta to quant_biases[3] (about −2..+2).",
        &opsin_quant_bias_3, ParseOpsinQuantBias3Opt);
    cmdline->AddOptionFlag(
        '\0', "opsin-inverse",
        "XYB only: apply the exact inverse of a prior opsin slider pass. Use the "
        "same\n"
        "    --opsin-exposure / --opsin-temperature / --opsin-tint / --opsin-hue "
        "*values*\n"
        "    as the forward run (do not negate). At least one of those sliders "
        "must be set.",
        &opsin_inverse, &jpegxl::tools::SetBooleanTrue);
    cmdline->AddOptionValue(
        '\0', "set-opsin", "SPEC",
        "Set the XYB inverse opsin bundle exactly (bit-exact; used by undo "
        "commands of the --opsin-* options). SPEC is 'default' (default "
        "transform data), 'implicit' (custom transform data with the default "
        "opsin bundle) or 64 hex digits: the 16 F16 values inv_mat[9], "
        "opsin_biases[3], quant_biases[4].",
        &set_opsin, StoreExtractIccPath);
    cmdline->AddHelpText("\nCrop:", 0);
    cmdline->AddOptionValue(
        '\0', "crop", "WxH or WxHXY",
        "Reversible metadata-only canvas resize / crop. WxH is the new canvas\n"
        "size. X and Y are optional signed offsets: output pixel (px,py) "
        "shows\n"
        "input pixel (px+X, py+Y). Coordinates are in display space (as "
        "decoders\n"
        "such as djxl show the image after applying the orientation tag); "
        "when\n"
        "the tag is identity, this matches codestream pixel coordinates. "
        "Any\n"
        "signed combination is allowed (e.g. 500x500+200-300 on a 600x600 "
        "image\n"
        "can add padding on the right/bottom). Encoded frame dimensions stay "
        "as in\n"
        "the bitstream; when a frame has no crop, it is treated as "
        "full-canvas for\n"
        "positioning. LF and ReferenceOnly frames are not modified. No "
        "compressed\n"
        "sample data is re-encoded.",
        &crop, ParseCropOpt);
    cmdline->AddHelpText("\nFrames (selection, order, append):", 0);
    cmdline->AddOptionValue(
        '\0', "frames", "N[,N...]",
        "Apply the frame-level operations below only to the listed codestream "
        "frame\n"
        "indices (0-based, in codestream order; match the first number on each\n"
        "`frame_region:` line from --info). Omit --frames to affect every "
        "regular or\n"
        "skip-progressive frame (LF and reference-only frames are always left "
        "unchanged).\n"
        "With --keep-listed-frames and no --keep-frames, the same list selects "
        "which\n"
        "frames to retain (legacy); prefer --keep-frames for that case so "
        "--frames can\n"
        "still mean “filter only” independently.",
        &frames, ParseFramesArg);
    cmdline->AddOptionValue(
        '\0', "keep-frames", "N[,N...]",
        "With --keep-listed-frames only: codestream frame indices to keep, in "
        "output\n"
        "order (reorder and/or subset; an index may repeat to copy the frame, "
        "e.g.\n"
        "0,1,2,1 for ping-pong). Other frame-level operations still use "
        "--frames when given.\n"
        "When --keep-listed-frames is set and --keep-frames is omitted, "
        "--frames supplies\n"
        "the keep list (backward compatible).",
        &keep_frames, ParseKeepFramesArg);
    cmdline->AddOptionFlag(
        '\0', "keep-listed-frames",
        "Rewrite the codestream to contain only the frames listed in "
        "--keep-frames\n"
        "(or in --frames when --keep-frames is omitted), in the order given "
        "(reorder,\n"
        "subset and/or repeat; with --frames, duplicates are deduplicated).\n"
        "Verbatim compressed frame data is preserved; the last kept frame must "
        "be regular or\n"
        "skip-progressive.\n"
        "A warning is printed when a kept frame now blends over, updates or "
        "takes patches\n"
        "from a different reference frame than before (e.g. reversing an "
        "animation whose\n"
        "frames only store what changed). Requires OUTPUT and (--keep-frames "
        "or --frames).",
        &keep_listed_frames, &jpegxl::tools::SetBooleanTrue);
    cmdline->AddOptionValue(
        '\0', "append-jxl", "FILE",
        "After reading INPUT, concatenate the codestream frames of FILE after "
        "those of INPUT.\n"
        "The output canvas is max(INPUT, FILE) in width and height; frames that "
        "used implicit full-canvas\n"
        "geometry on the smaller side get an explicit crop to that side's canvas "
        "size at origin (0,0).\n"
        "Compatibility is only: same number of extra channels; both XYB or both "
        "non-XYB;\n"
        "when non-XYB, the main bit depth must match. The last frame of INPUT\n"
        "is rewritten with is_last=false; FILE's image header bytes are "
        "skipped. Decoder output may still\n"
        "fail if appended frames depend on reference state that does not match "
        "the end of INPUT. Requires OUTPUT.",
        &append_jxl, StoreExtractIccPath);
    cmdline->AddOptionFlag(
        '\0', "append-jxl-skip-compat-check",
        "With --append-jxl only: skip the XYB / bit-depth / extra-channel "
        "header compatibility check (may produce invalid output).",
        &append_jxl_skip_compat_check, &jpegxl::tools::SetBooleanTrue);
    cmdline->AddOptionFlag(
        '\0', "append-dummy-tail",
        "Append a fixed minimal 42×3 modular all-zero terminal frame after "
        "INPUT's frames (skips header compatibility vs INPUT). After merge the "
        "previous frame saves to reference slot 1 and the tail uses kAdd with "
        "blending source 1 (zeros added to that slot). "
        "Requires OUTPUT; do not use with --append-jxl.",
        &append_dummy_tail, &jpegxl::tools::SetBooleanTrue);
    cmdline->AddHelpText("\nFrame blend, timing, names, and layout:", 0);
    cmdline->AddOptionValue(
        '\0', "set-frame-blends", "SPEC[,SPEC...]",
        "Per-frame blend overrides. Each SPEC is INDEX:MODE with optional "
        ",FIELD=VAL\n"
        "    tails: alpha=N, clamp=0|1|true|false, source=N, target=N "
        "(comma-separated within one\n"
        "    frame). target= sets save_as_reference (reference slot 0–3) and "
        "is only allowed when\n"
        "    the frame is not last in the codestream. Values are written as "
        "given (decoder behavior may vary if "
        "they do not\n"
        "    match the bitstream rules for the chosen mode). MODE is 0–4 or "
        "replace|add|blend|alpha_weighted_add|mul. Separate frames\n"
        "    with a comma only when the next token looks like a new INDEX: "
        "e.g.\n"
        "    0:blend,alpha=0,clamp=1,1:add\n"
        "    Optional fields apply only when serialized for that mode (see "
        "ReadBlendingInfo).",
        &set_frame_blends, ParseSetFrameBlendsArg);
    cmdline->AddOptionValue(
        '\0', "set-frame-durations", "INDEX:TICKS[,INDEX:TICKS...]",
        "Set frame duration (animation ticks) on regular / skip-progressive "
        "frames.\n"
        "Requires have_animation in the codestream.",
        &set_frame_durations, ParseSetFrameDurationsArg);
    cmdline->AddOptionValue(
        '\0', "set-frame-names", "INDEX:VALUE[,INDEX:VALUE...]",
        "Set per-frame name bytes (UTF-8) on regular / skip-progressive "
        "frames.\n"
        "    VALUE : even-length hex (same encoding as `name_hex=` from "
        "--info), an unquoted\n"
        "            literal when it is not even-length all-hex (no spaces), "
        "or a double-quoted\n"
        "            literal for spaces, commas, hex-like ASCII, etc. "
        "(use \\\" and \\\\ inside quotes).\n"
        "            Use INDEX: with nothing after ':' to clear. Indices "
        "refer to codestream order\n"
        "            after other edits in this run (e.g. after "
        "--keep-listed-frames).",
        &set_frame_names, ParseSetFrameNamesArg);
    cmdline->AddOptionValue(
        '\0', "set-frame-types", "INDEX:TYPE[:FIELD=N...][,INDEX:TYPE...]",
        "Change the frame type of specific codestream frames. TYPE is one of:\n"
        "    regular    : display frame (composited or is_last)\n"
        "    ref_only   : saved to a reference slot but not displayed\n"
        "    skip_prog  : like regular but used in progressive scans\n"
        "LF frame conversions are not supported. Triggers a full frame-header\n"
        "re-encode. Useful for debugging: turn a reference-only patch frame into\n"
        "a regular frame to make its pixel content visible to decoders.\n"
        "INDEX addresses the input codestream: this runs before\n"
        "--keep-listed-frames, so a retyped frame may become the last kept one.\n"
        "Conversions whose output could not be decoded are refused: a partial\n"
        "frame whose reference slot a later frame still reads, a patch source\n"
        "leaving ref_only, a frame with more than one pass entering it, or a\n"
        "displayed frame needing blending the colour encoding cannot support.\n"
        "A reference-only header carries no blending info, is_last, origin or\n"
        "duration, so leaving that type invents defaults. Optional :FIELD=N\n"
        "suffixes set them back -- last, sbct, blend, src, alpha, clamp, dur,\n"
        "x0, y0 -- which is what --check_reversible emits to undo the change.",
        &set_frame_types, ParseSetFrameTypesArg);
    cmdline->AddOptionValue(
        '\0', "set-frame-region", "INDEX:WxH+X+Y[,INDEX:WxH+X+Y...]",
        "Reposition a regular or skip-progressive frame's display rectangle "
        "(WxH+X+Y in\n"
        "    the same oriented display space as `jxltran --info` and --crop). "
        "Width and height\n"
        "    must match the frame's current display size (move only). Applied "
        "before --crop in\n"
        "    this run. LF and reference-only frames are rejected; a full-canvas "
        "frame cannot\n"
        "    be moved.",
        &set_frame_regions, ParseSetFrameRegionsArg);
    cmdline->AddHelpText(
        "\nCodestream signal (TOC, noise, filtering, splines):", 0);
    cmdline->AddOptionValue(
        '\0', "group_order", "keep|0|1|progressive|custom",
        "TOC section order in regular / skip-progressive frames.\n"
        "    keep         : leave permutation and sizes unchanged.\n"
        "    0            : strip TOC permutation (logical order in the "
        "bitstream).\n"
        "    1            : center-first AC group order (matches cjxl "
        "--group_order=1; rewrites\n"
        "                   stream-order section bytes and the TOC permutation).\n"
        "    progressive  : if stream order is non-progressive (HF spatial "
        "groups appear\n"
        "                   before lf_global and every lf_group have been "
        "signaled),\n"
        "                   strip permutation like 0; otherwise keep (e.g. "
        "center-first\n"
        "                   order that still signals all LF data before HF).\n"
        "    custom       : AC groups in the order given by "
        "--group_order_list (implied\n"
        "                   by that option).",
        &group_order, ParseGroupOrder);
    cmdline->AddOptionValue(
        '\0', "group_order_list", "G[,G...]",
        "AC group load order: raster group indices (row-major), loaded first "
        "in this order\n"
        "in every pass. Groups not listed follow in center-first order (see "
        "--center_x /\n"
        "--center_y). LF data stays in front, so the frame remains "
        "progressively decodable.\n"
        "Implies --group_order=custom.",
        &group_order_list, ParseGroupOrderList);
    cmdline->AddOptionValue(
        '\0', "toc-permutation", "LIST",
        "Restore a frame's TOC section order verbatim: FRAME:NBITS:HEX, "
        "comma-separated,\n"
        "with the permutation bits as stored (flag + Lehmer entropy, LSB-first); "
        "NBITS 0\n"
        "removes the permutation. Used by the reversible undo of --group_order.",
        &toc_permutation, ParseSplineBitsArg);
    cmdline->AddOptionValue(
        '\0', "center_x", "X",
        "With --group_order=1, image X coordinate (pixels) for the center used "
        "to pick the\n"
        "starting side of the center-first spiral (-1 = image center, matching "
        "cjxl). Ignored for other modes.",
        &center_x, ParseCenterI64);
    cmdline->AddOptionValue(
        '\0', "center_y", "Y",
        "With --group_order=1, image Y coordinate for the spiral center (-1 = "
        "image center).\n"
        "Ignored for other modes.",
        &center_y, ParseCenterI64);
    cmdline->AddOptionValue(
        '\0', "set-photon-noise-iso", "ISO",
        "Rewrite the synthetic noise LUT in regular / skip-progressive frames "
        "(modular\n"
        "or VarDCT), using the same ISO-based model as libjxl "
        "(cjxl --photon_noise_iso).\n"
        "0 clears the kNoise flag and removes the 80-bit LUT from DC global. "
        "Each\n"
        "edited frame must have no patches or splines. When DC-global size "
        "changes,\n"
        "the TOC permutation entropy is copied verbatim from the input and only "
        "the\n"
        "U32 size codewords are re-encoded. Compressed sample values are "
        "unchanged.",
        &photon_iso, ParsePhotonIsoOpt);
    cmdline->AddOptionValue(
        '\0', "set-photon-noise-weights", "WEIGHTS",
        "Like --set-photon-noise-iso but set the 8×10-bit LUT directly: either "
        "eight\n"
        "comma-separated floats (same scale as the ISO model LUT) or 20 hex "
        "digits for\n"
        "the verbatim 10-byte bitstream block. All-zero / empty LUT removes "
        "kNoise.\n"
        "Mutually exclusive with --set-photon-noise-iso on the same run.",
        &photon_weights, StoreGabStringArg);
    cmdline->AddOptionValue(
        '\0', "lf-dc-quant-mul", "X,Y,B",
        "Multiply the three LF channel dequantization factors in DC global "
        "(after photon noise, same bundle as libjxl DequantMatrices::DecodeDC). "
        "Each factor must be a finite positive float; 1 leaves that channel "
        "unchanged. "
        "Default implicit wire values are 1/32, 1/4, 1/2 per channel. Requires a "
        "successful LF-global prefix parse, no spline edit on the frame, and no "
        "TOC strip / center-first shuffle (TOC permutation may be non-empty).",
        &lf_dc_quant_mul, ParseLfDcQuantMulOpt);
    cmdline->AddOptionValue(
        '\0', "set-lf-dc-quant", "SPEC|FRAME:SPEC[,...]",
        "Set the LF channel dequantization bundle exactly (bit-exact; used by "
        "undo commands of --lf-dc-quant-mul).\n"
        "SPEC is 'default' (the 1-bit implicit-default bundle) or 12 hex "
        "digits: the three F16 wire values X, Y, B (explicit form).\n"
        "Without FRAME it applies to every regular / skip-progressive frame "
        "(or those in --frames).",
        &set_lf_dc_quant, ParseSetLfDcQuantOpt);
    cmdline->AddOptionValue(
        '\0', "lf-global-scale", "N",
        "VarDCT only: set the quantizer global_scale U32 in LF-global (same "
        "QuantizerParams bundle as libjxl immediately after LF dequant). "
        "Integer 1..73728 (libjxl itself encodes at most 32768, JPEG recompression uses 65536); leaves quant_dc unchanged from the input. Same spline / "
        "TOC-strip constraints as --lf-dc-quant-mul.",
        &lf_global_scale, ParseLfGlobalScaleOpt);
    cmdline->AddOptionValue(
        '\0', "lf-global-unpad", "FRAME:BITS[,...]",
        "With --lf-global-scale or --set-lf-chan-corr: write the canonical "
        "bundles and drop BITS (1..7) zero bits from the end of LF-global "
        "section 0 instead of padding. Emitted by undo commands to remove "
        "padding that an earlier edit appended.",
        &lf_global_scale_unpad, ParseLfGlobalScaleUnpadArg);
    cmdline->AddOptionValue(
        '\0', "lf-global-scale-unpad", "FRAME:BITS[,...]",
        "Old name of --lf-global-unpad.", &lf_global_scale_unpad,
        ParseLfGlobalScaleUnpadArg, 2);
    cmdline->AddOptionValue(
        '\0', "saturation", "S",
        "Scale the colour saturation by S (header fields only; no "
        "coefficient changes, exact undo). XYB images: via the inverse opsin "
        "matrix (see --saturation-method). Otherwise, or with "
        "--saturation-method=dequant, VarDCT frames only:\n"
        "LF: m_x_lf and m_b_lf x S (as --lf-dc-quant-mul=S,1,S). XYB HF: "
        "x_qm_scale / b_qm_scale step by k (factor 0.8^k, k = log(S)/log(0.8) "
        "rounded towards zero, clamped to 0..7), with the chroma-from-luma "
        "factors scaled along. The effective factors are printed. Modular "
        "frames are skipped; recompressed JPEGs only get the LF part.",
        &saturation, ParseSaturationOpt);
    cmdline->AddOptionValue(
        '\0', "saturation-method", "opsin|dequant",
        "How --saturation is applied. 'opsin' (default for XYB images): "
        "left-multiply the inverse opsin matrix in the image header by a "
        "saturation matrix about linear Rec. 709 luminance; exact per pixel, "
        "all frames, VarDCT and Modular, 0 <= S <= 8 (0 = greyscale). "
        "'dequant' (default otherwise, and with --frames): the chroma "
        "dequantization method described above.",
        &saturation_method, ParseSaturationMethodOpt);
    cmdline->AddOptionValue(
        '\0', "set-qm-scale", "X/B|FRAME:X/B[,...]",
        "Set x_qm_scale and b_qm_scale (0..7) in the frame header of XYB "
        "VarDCT frames (HF X / B dequantization x 0.8^(value-2); defaults "
        "3/2). Used by undo commands of --saturation.",
        &set_qm_scale, ParseSetQmScaleOpt);
    cmdline->AddOptionValue(
        '\0', "set-lf-chan-corr", "SPEC|FRAME:SPEC[,...]",
        "Set the VarDCT LfChannelCorrelation bundle (chroma from luma) "
        "exactly. SPEC is 'default' or CF/BX/BB/XLF/BLF[/sN]: colour_factor, "
        "base_correlation_x and _b as 4-hex-digit F16, x_factor_lf and "
        "b_factor_lf, and an optional non-canonical U32 selector N. Used by "
        "undo commands of --saturation.",
        &set_lf_chan_corr, ParseSetLfChanCorrOpt);
    cmdline->AddOptionValue(
        '\0', "set-epf-iters", "N",
        "Set edge-preserving filter (EPF) iteration count (0–3) in the frame "
        "restoration\n"
        "bundle (same 2-bit field as libjxl). The all-default loop filter "
        "means 2;\n"
        "libjxl writes an explicit 0 for modular frames. Enabling EPF on "
        "modular sets "
        "epf_sigma_for_modular to 1.0\n"
        "when it was unset/zero. LF and reference-only frames are skipped.",
        &epf_iters, ParseEpfItersOpt);
    cmdline->AddOptionValue(
        '\0', "set-loop-filter", "SPEC|FRAME:SPEC[,...]",
        "Replace the whole loop filter (restoration filter) bundle: Gaborish "
        "and EPF.\n"
        "SPEC is 'default' (the 1-bit all-default bundle) or the hex of a "
        "serialized\n"
        "bundle. Without FRAME it applies to every regular / skip-progressive "
        "frame\n"
        "(or those in --frames). This is what --check_reversible emits to undo "
        "--gab-*\n"
        "and --set-epf-* edits exactly.",
        &loop_filter, ParseLoopFilterOpt);
    cmdline->AddOptionValue(
        '\0', "set-lf-smoothing", "on|off",
        "Enable or disable adaptive LF smoothing (the frame-header flag "
        "libjxl calls\n"
        "kSkipAdaptiveDCSmoothing) in VarDCT regular / skip-progressive "
        "frames. Frames\n"
        "that take their LF from an LF frame never smooth and are skipped. "
        "Turning it on\n"
        "for a chroma-subsampled frame, or with JPEG reconstruction data, only "
        "warns:\n"
        "libjxl rejects the former and reconstructs a different JPEG for the "
        "latter.",
        &lf_smoothing, ParseLfSmoothingOpt);
    cmdline->AddOptionValue(
        '\0', "set-epf-amplitude-scale", "F",
        "Scale overall EPF strength by factor F (>1 stronger, <1 weaker).\n"
        "VarDCT: multiplies effective epf_quant_mul (implicit 0.46 when\n"
        "epf_sigma_custom is false). Modular: multiplies epf_sigma_for_modular\n"
        "(implicit 1.0). Values within tolerance of decoder defaults snap to\n"
        "implicit encoding (VarDCT: epf_sigma_custom off; modular: sigma 1.0).\n"
        "Skipped on frames with epf_iters==0 and on LF / reference-only frames.",
        &epf_amp_scale, ParseEpfAmpScaleOpt);
    cmdline->AddOptionValue(
        '\0', "set-epf-uniformity", "U",
        "VarDCT only (ignored on modular). When EPF is on, sets epf_sharp_lut "
        "by mixing\n"
        "the decoder default ramp {0,1/7,…,1} with all ones: U=0 keeps the "
        "implicit\n"
        "ramp (epf_sharp_custom off), U=1 is all ones, U=0.5 is in between. "
        "LF and\n"
        "reference-only frames are skipped.",
        &epf_uniform, ParseEpfUniformOpt);
    cmdline->AddOptionValue(
        '\0', "gab-blur", "A",
        "Reversible Gaborish blur (A>=0). Per XYB channel, s=w1+w2 is moved in\n"
        "logit space (s clamped to [-0.45, 2]); blur and sharpen use opposite\n"
        "steps so the same A cancels. From the default kernel sum, sharpen A=1\n"
        "moves s halfway toward the minimum (max sharp). Weights matching the\n"
        "implicit encoder defaults snap to gab_custom off. Effective baseline\n"
        "matches --info gab_effective: gab off → 0; packed restoration\n"
        "all_default → implicit default gab (libjxl defaults); gab on implicit →\n"
        "same; custom → stored weights.\n"
        "LF and reference-only frames are skipped. Mutually exclusive with\n"
        "--gab-sharpen and --gab-weights.",
        &gab_blur, StoreGabStringArg);
    cmdline->AddOptionValue(
        '\0', "gab-sharpen", "A",
        "Reversible Gaborish sharpen (A>=0): inverse of --gab-blur in logit(s)\n"
        "with the same A. libjxl rejects only near-singular kernels where\n"
        "|1+4*(w1+w2)| < 1e-8 per channel. LF and reference-only frames are\n"
        "skipped. Mutually exclusive with --gab-blur and --gab-weights.",
        &gab_sharpen, StoreGabStringArg);
    cmdline->AddOptionValue(
        '\0', "gab-weights", "x1,x2,y1,y2,b1,b2",
        "Set all six Gaborish weights (comma-separated, unnormalized).\n"
        "Order: gab_x_weight1, gab_x_weight2, gab_y_weight1, gab_y_weight2,\n"
        "gab_b_weight1, gab_b_weight2. Values may be negative if each channel\n"
        "still satisfies |1+4*(w1+w2)| >= 1e-8 after normalization. LF and\n"
        "reference-only frames are skipped. Mutually exclusive with --gab-blur "
        "and\n"
        "--gab-sharpen.",
        &gab_weights, StoreGabStringArg);
    cmdline->AddOptionValue(
        '\0', "set-splines-from", "FILE",
        "Replace LF-global spline bundles from FILE (from --extract-splines), or "
        "insert\n"
        "new splines when the frame has no kSplines flag (the flag is then set). "
        "Requires\n"
        "a successful LF-global prefix parse. Re-encoded spline entropy may use "
        "any\n"
        "bit length; the frame body stays byte-aligned with trailing zero bits "
        "when\n"
        "needed (downstream bit phase may shift). Incompatible with stripped TOC\n"
        "permutation on the same pass.",
        &set_splines_from, StoreExtractIccPath);
    cmdline->AddOptionValue(
        '\0', "clear-splines-frames", "LIST",
        "Remove LF-global spline bundles on the listed codestream frame indices "
        "(comma-\n"
        "separated, 0-based). Inverse of --set-splines-from when those frames had "
        "no splines\n"
        "before insertion. Mutually exclusive with --set-splines-from on the "
        "same pass.\n"
        "Reversible (the undo restores the original bits with "
        "--set-spline-bits).",
        &clear_splines_frames, ParseFramesArg);
    cmdline->AddOptionValue(
        '\0', "set-spline-bits", "LIST",
        "Replace the LF-global spline entropy of a frame verbatim: "
        "FRAME:NBITS:HEX,\n"
        "comma-separated, with ceil(NBITS/8) hex bytes (bits LSB-first, as "
        "stored).\n"
        "NBITS 0 removes the splines. Used by the reversible undo of spline "
        "edits.",
        &set_spline_bits, ParseSplineBitsArg);
    cmdline->AddOptionValue(
        '\0', "lf-global-chunk0-tail-trim-bytes", "LIST",
        "After --clear-splines-frames or --set-spline-bits in the same pass, "
        "shrink LF-global physical "
        "TOC\n"
        "section 0 by LIST trailing whole zero bytes (syntax: FRAME:BYTES with "
        "BYTES\n"
        "1 or 2, comma-separated). Required for exact byte-for-byte undo when "
        "spline\n"
        "insert/remove left extra zero padding vs the pre-edit codestream. Each "
        "FRAME\n"
        "must be listed in --clear-splines-frames or --set-spline-bits.",
        &lf_chunk0_tail_trim, ParseLfChunk0TailTrimArg);
    cmdline->AddHelpText("\nDebugging:", 0);
    cmdline->AddOptionFlag(
        'v', "verbose",
        "Log codestream header parse and rewrite to stderr.\n"
        "Each line: BYTE+BIT | field | value. Positions are absolute from the "
        "start of the codestream (reads) or from the start of the written "
        "codestream (writes), split as byte offset + bit index within that "
        "byte.",
        &verbose, &jpegxl::tools::SetBooleanTrue);
    cmdline->AddOptionFlag(
        '\0', "check_reversible",
        "After writing OUTPUT, verify lossless codestream round-trip: identity "
        "copy\n"
        "(no codestream-changing flags), or the emitted reversible_undo steps "
        "vs the\n"
        "codestream snapshot before transforms. --container remux (bare or "
        "ISOBMFF)\n"
        "and --group_order TOC rewrites use the same check. Prints "
        "reversible_check:\n"
        "not_reversible | ok | mismatch.",
        &check_reversible, &jpegxl::tools::SetBooleanTrue);
  }
};

}  // namespace

static uint32_t EpfItersEffectiveForInfo(const jxltran::FrameHeader& fh) {
  if (fh.restoration.all_default) return 2;
  return std::min(3u, fh.restoration.epf_iters);
}

static bool InfoModeUsesNonDefaultOptions(const Args& a) {
  return a.container != ContainerOpt::kAsIs || a.jxlp != JxlpOpt::kAsIs ||
         a.strip != 0 ||
         a.box_order.order != jxltran::BoxOrder::kAsIs ||
         a.brob.mode != jxltran::BrobOpt::kAsIs || a.set_orientation != 0 ||
         a.rel_orientation != 0 || a.set_bits_per_sample != 0 ||
         a.main_float.set || a.main_exp.set ||
         a.num_loops.set || a.tps.set || a.intensity_target.set ||
         a.crop.set || a.frames.set ||
         a.keep_frames.set || a.keep_listed_frames ||
         a.group_order != jxltran::TocGroupOrderCli::kKeep || a.photon_iso.set ||
         a.photon_weights != nullptr || a.lf_dc_quant_mul.set ||
         a.set_lf_dc_quant.set ||
         a.lf_global_scale.set || a.saturation.set || a.set_qm_scale.set ||
         a.set_lf_chan_corr.set || a.set_splines_from != nullptr ||
         a.clear_splines_frames.set || a.set_spline_bits.set ||
         a.toc_permutation.set ||
         a.lf_chunk0_tail_trim.set ||
         a.gab_blur != nullptr ||
         a.gab_sharpen != nullptr || a.gab_weights != nullptr ||
         a.NeedsEpfIters() || a.NeedsEpfAmpScale() || a.NeedsEpfUniformity() ||
         a.NeedsLfSmoothing() || a.NeedsLoopFilter() ||
         a.NeedsOpsinAdjust() || a.opsin_inverse || a.NeedsSetOpsin() ||
         a.NeedsSetFrameBlends() ||
         a.NeedsSetFrameDurations() || a.NeedsSetFrameNames() ||
         a.NeedsSetFrameTypes() || a.NeedsSetFrameRegions() ||
         a.append_jxl != nullptr ||
         a.append_jxl_skip_compat_check || a.append_dummy_tail ||
         a.check_reversible;
}

static const char* FrameTypeInfoSlug(uint32_t ft) {
  switch (ft) {
    case jxltran::kFrameTypeRegular:
      return "regular";
    case jxltran::kFrameTypeLF:
      return "lf";
    case jxltran::kFrameTypeReferenceOnly:
      return "ref_only";
    case jxltran::kFrameTypeSkipProgressive:
      return "skip_prog";
    default:
      return "unknown";
  }
}

static const char* BlendModeInfoSlug(uint32_t m) {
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
      return "unknown";
  }
}

static bool IccDataColorSpaceIsCmyk(const std::vector<uint8_t>& icc) {
  if (icc.size() < 20) return false;
  auto lower = [](uint8_t b) {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(b)));
  };
  return lower(icc[16]) == 'c' && lower(icc[17]) == 'm' &&
         lower(icc[18]) == 'y' && lower(icc[19]) == 'k';
}

static bool MetadataHasExplicitBlackExtra(const jxltran::ImageMetadata& im) {
  const size_t n = static_cast<size_t>(im.num_extra);
  for (size_t i = 0; i < n && i < im.ec_info.size(); ++i) {
    const jxltran::ExtraChannelInfo& ec = im.ec_info[i];
    if (!ec.d_alpha && ec.type == jxltran::ExtraChannelType::kBlack) {
      return true;
    }
  }
  return false;
}

static void PrintJxlInfoStdout(const jxltran::ParsedCodestream& parsed) {
  uint32_t orient = parsed.image.metadata.orientation;
  if (orient < 1 || orient > 8) orient = 1;
  uint32_t dw = 0;
  uint32_t dh = 0;
  const uint32_t canvas_w = parsed.image.size.width;
  const uint32_t canvas_h = parsed.image.size.height;
  jxltran::OrientedCanvasDimensions(orient, canvas_w, canvas_h, &dw, &dh);
  printf("dimensions: %u x %u\n", dw, dh);
  printf("exif_orientation: %u\n", orient);
  printf("animation: %s\n",
         parsed.image.metadata.have_animation ? "yes" : "no");
  printf("xyb_encoded: %s\n",
         parsed.image.metadata.xyb_encoded ? "yes" : "no");
  const jxltran::ImageMetadata& im = parsed.image.metadata;
  const bool icc_cmyk =
      im.colour_encoding.want_icc &&
      IccDataColorSpaceIsCmyk(parsed.image.icc_bytes);
  const char* mclabel = "RGB";
  if (im.xyb_encoded) {
    mclabel = "XYB";
  } else {
    bool any_ycbcr = false;
    bool regular_without_ycbcr = false;
    for (const jxltran::FramedUnit& fu : parsed.frames) {
      const jxltran::FrameHeader& fh = fu.frame;
      if (fh.frame_type != jxltran::kFrameTypeRegular &&
          fh.frame_type != jxltran::kFrameTypeSkipProgressive) {
        continue;
      }
      if (fh.do_YCbCr) {
        any_ycbcr = true;
      } else {
        regular_without_ycbcr = true;
      }
    }
    if (any_ycbcr && regular_without_ycbcr) {
      mclabel = "mixed";
    } else if (any_ycbcr) {
      mclabel = "YCbCr";
    } else if (im.colour_encoding.colour_space == jxltran::ColourSpace::kGrey) {
      mclabel = "Grey";
    } else {
      mclabel = "RGB";
    }
  }
  const bool cmyk_rgb_main =
      icc_cmyk && !im.xyb_encoded && std::strcmp(mclabel, "RGB") == 0;
  const char* mclabel_out = cmyk_rgb_main ? "CMY" : mclabel;
  printf("main_colour: label=%s bits=%" PRIu32 " float_sample=%s",
         mclabel_out, im.bit_depth.bits_per_sample,
         im.bit_depth.float_sample ? "yes" : "no");
  if (im.bit_depth.float_sample) {
    printf(" exp_bits=%" PRIu32, im.bit_depth.exp_bits);
  }
  printf(" want_icc=%s\n", im.colour_encoding.want_icc ? "yes" : "no");
  if (icc_cmyk) {
    fputs("icc_data_space: CMYK\n", stdout);
  }
  printf("num_extra: %" PRIu32 "\n", parsed.image.metadata.num_extra);
  {
    const jxltran::ToneMapping& tm = im.tone_mapping;
    if (im.all_default) {
      printf("tone_mapping: default (image metadata all_default)\n");
    } else if (tm.all_default) {
      printf("tone_mapping: default\n");
    } else {
      printf(
          "tone_mapping: intensity_target=%.9g min_nits=%.9g "
          "relative_to_max_display=%s linear_below=%.9g\n",
          static_cast<double>(jxltran::F16BitsToFloat(tm.intensity_target)),
          static_cast<double>(jxltran::F16BitsToFloat(tm.min_nits)),
          tm.relative_to_max_display ? "true" : "false",
          static_cast<double>(jxltran::F16BitsToFloat(tm.linear_below)));
    }
  }
  bool has_alpha_channel = false;
  for (const auto& ec : parsed.image.metadata.ec_info) {
    if (ec.type == jxltran::ExtraChannelType::kAlpha) {
      has_alpha_channel = true;
      break;
    }
  }
  printf("has_alpha_channel: %s\n", has_alpha_channel ? "yes" : "no");

  for (uint32_t i = 0; i < parsed.image.metadata.num_extra; ++i) {
    const jxltran::ExtraChannelInfo& ec = parsed.image.metadata.ec_info[i];
    printf("extra_channel: %" PRIu32 " d_alpha=%s", i,
           ec.d_alpha ? "yes" : "no");
    if (!ec.d_alpha) {
      const char* tslug = "unknown";
      switch (ec.type) {
        case jxltran::ExtraChannelType::kAlpha:
          tslug = "alpha";
          break;
        case jxltran::ExtraChannelType::kDepth:
          tslug = "depth";
          break;
        case jxltran::ExtraChannelType::kSpotColour:
          tslug = "spot";
          break;
        case jxltran::ExtraChannelType::kSelectionMask:
          tslug = "selection";
          break;
        case jxltran::ExtraChannelType::kBlack:
          tslug = "black";
          break;
        case jxltran::ExtraChannelType::kCFA:
          tslug = "cfa";
          break;
        case jxltran::ExtraChannelType::kThermal:
          tslug = "thermal";
          break;
        case jxltran::ExtraChannelType::kNonOptional:
          tslug = "nonoptional";
          break;
        case jxltran::ExtraChannelType::kOptional:
          tslug = "optional";
          break;
      }
      printf(" type=%s dim_shift=%" PRIu32 " bits=%" PRIu32 " float_sample=%s",
             tslug, ec.dim_shift, ec.bit_depth.bits_per_sample,
             ec.bit_depth.float_sample ? "yes" : "no");
      if (ec.bit_depth.float_sample) {
        printf(" exp_bits=%" PRIu32, ec.bit_depth.exp_bits);
      }
      fputs(" name_hex=", stdout);
      for (uint8_t c : ec.name) printf("%02x", c);
      if (ec.type == jxltran::ExtraChannelType::kAlpha) {
        printf(" alpha_associated=%s", ec.alpha_associated ? "yes" : "no");
      }
      if (ec.type == jxltran::ExtraChannelType::kSpotColour) {
        printf(" spot_rgb_solidity=%.9g,%.9g,%.9g,%.9g",
               static_cast<double>(jxltran::F16BitsToFloat(ec.spot_red)),
               static_cast<double>(jxltran::F16BitsToFloat(ec.spot_green)),
               static_cast<double>(jxltran::F16BitsToFloat(ec.spot_blue)),
               static_cast<double>(jxltran::F16BitsToFloat(ec.spot_solidity)));
      }
      if (ec.type == jxltran::ExtraChannelType::kCFA) {
        printf(" cfa_channel=%" PRIu32,
               static_cast<unsigned>(ec.cfa_channel));
      }
    } else {
      printf(" type=alpha(implicit) dim_shift=%" PRIu32, ec.dim_shift);
    }
    fputc('\n', stdout);
  }
  if (cmyk_rgb_main && !MetadataHasExplicitBlackExtra(im)) {
    fputs("implicit_cmyk_k: yes\n", stdout);
  }

  for (size_t i = 0; i < parsed.frames.size(); ++i) {
    const jxltran::FrameHeader& fh = parsed.frames[i].frame;
    int64_t sx0 = 0;
    int64_t sy0 = 0;
    uint64_t rw = canvas_w;
    uint64_t rh = canvas_h;
    if (fh.have_crop) {
      const int32_t x0 = (fh.frame_type != jxltran::kFrameTypeReferenceOnly)
                             ? jxltran::UnpackSigned(fh.ux0)
                             : 0;
      const int32_t y0 = (fh.frame_type != jxltran::kFrameTypeReferenceOnly)
                             ? jxltran::UnpackSigned(fh.uy0)
                             : 0;
      sx0 = x0;
      sy0 = y0;
      rw = fh.crop_width;
      rh = fh.crop_height;
    }
    int64_t dx = 0;
    int64_t dy = 0;
    uint64_t dtw = 0;
    uint64_t dth = 0;
    jxltran::StorageRectToDisplayAabb(orient, canvas_w, canvas_h, sx0, sy0, rw,
                                        rh, &dx, &dy, &dtw, &dth);
    printf("frame_region: %" PRIuS " %" PRIu64 "x%" PRIu64, i, dtw, dth);
    if (dx >= 0) {
      printf("+%" PRId64, dx);
    } else {
      printf("%" PRId64, dx);
    }
    if (dy >= 0) {
      printf("+%" PRId64 "\n", dy);
    } else {
      printf("%" PRId64 "\n", dy);
    }
    printf("frame_upsampling: %" PRIuS " %u\n", i,
           std::max<uint32_t>(1u, fh.upsampling));
    const uint32_t ft = fh.frame_type;
    const char* encslug = "-";
    if (ft == jxltran::kFrameTypeRegular ||
        ft == jxltran::kFrameTypeSkipProgressive) {
      encslug = (fh.encoding == jxltran::kFrameEncModular) ? "modular" : "vardct";
    }
    printf("frame_layer: %" PRIuS " type=%s encoding=%s", i, FrameTypeInfoSlug(ft),
           encslug);
    if (ft == jxltran::kFrameTypeRegular ||
        ft == jxltran::kFrameTypeSkipProgressive) {
      printf(" blend=%s duration=%" PRIu32 " alpha_ch=%" PRIu32
             " clamp=%u source=%" PRIu32 " target=%" PRIu32 " is_last=%u",
             BlendModeInfoSlug(fh.blending_info.mode),
             parsed.image.metadata.have_animation ? fh.duration : 0u,
             fh.blending_info.alpha_channel,
             fh.blending_info.clamp ? 1u : 0u, fh.blending_info.source,
             (!fh.is_last) ? fh.save_as_reference : 0u,
             fh.is_last ? 1u : 0u);
    } else {
      fputs(" blend=skip duration=0", stdout);
    }
    if (!fh.name.empty()) {
      fputs(" name_hex=", stdout);
      for (uint8_t c : fh.name) printf("%02x", c);
    }
    fputc('\n', stdout);
    if (ft != jxltran::kFrameTypeLF &&
        ft != jxltran::kFrameTypeReferenceOnly) {
      float ew[6];
      jxltran::GabEffectiveWeights6(
          fh.encoding == jxltran::kFrameEncModular, fh.restoration.all_default,
          fh.restoration, ew);
      printf("gab_effective: %" PRIuS
             " %.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
             i, ew[0], ew[1], ew[2], ew[3], ew[4], ew[5]);
      const uint32_t epf_it = EpfItersEffectiveForInfo(fh);
      printf("epf_iters: %" PRIuS " %u\n", i, epf_it);
      if (jxltran::FrameHasAdaptiveLfSmoothingFlag(fh)) {
        // "subsampled": smoothing cannot be turned on for this frame.
        const bool subsampled = fh.jpeg_upsampling[0] != 0 ||
                                fh.jpeg_upsampling[1] != 0 ||
                                fh.jpeg_upsampling[2] != 0;
        printf("lf_smoothing: %" PRIuS " %s%s\n", i,
               jxltran::FrameAdaptiveLfSmoothingOn(fh) ? "on" : "off",
               subsampled ? " subsampled" : "");
      }
      float epf_amp = 0.f;
      if (jxltran::EpfEffectiveAmplitudeForInfo(
              fh.encoding == jxltran::kFrameEncModular,
              fh.restoration.all_default, fh.restoration, &epf_amp)) {
        printf("epf_amp_effective: %" PRIuS " %.9g\n", i, epf_amp);
      }
      const bool vardct = (fh.encoding != jxltran::kFrameEncModular);
      printf("epf_uniform_applies: %" PRIuS " %u\n", i,
             (vardct && epf_it > 0) ? 1u : 0u);
      if (vardct && epf_it > 0) {
        printf("epf_uniform_effective: %" PRIuS " %.9g\n", i,
               jxltran::EpfSharpUniformityForInfo(fh.restoration.all_default,
                                                  fh.restoration));
      }
      const jxltran::FramedUnit& fu = parsed.frames[i];
      if (vardct && fu.lf_global_quantizer_parsed) {
        printf("lf_global_scale: %" PRIuS " %u\n", i,
               static_cast<unsigned>(fu.lf_global_quantizer_global_scale));
      }
      if (vardct && parsed.image.metadata.xyb_encoded) {
        printf("qm_scale: %" PRIuS " %s\n", i,
               jxltran::QmScaleSpecOf(fh).c_str());
      }
      if (vardct && fu.lf_global_chan_corr_parsed) {
        printf("lf_chan_corr: %" PRIuS " %s\n", i,
               jxltran::LfChanCorrSpecOf(fu.lf_global_chan_corr).c_str());
      }
      if (fu.lf_global_noise_lut_abs_valid) {
        if (fu.lf_global_noise_raw_valid) {
          std::array<float, jxltran::kNoiseLutPoints> lut;
          jxltran::DecodeNoiseLutBits(fu.lf_global_noise_raw_bytes, &lut);
          printf("noise_lut: %" PRIuS, i);
          for (float v : lut) printf(" %.9g", static_cast<double>(v));
          fputc('\n', stdout);
          // Also print as 20 hex digits (the --set-photon-noise-weights format).
          printf("noise_lut_hex: %" PRIuS " ", i);
          for (uint8_t b : fu.lf_global_noise_raw_bytes) printf("%02x", b);
          fputc('\n', stdout);
        } else {
          printf("noise_lut: %" PRIuS " none\n", i);
        }
      }
    }
  }
}

// Codestream byte offsets of each frame start and of the end (the first entry
// is also the end of the image header). Empty if |cs| does not parse.
static std::vector<size_t> CodestreamBoundaries(const std::vector<uint8_t>& cs) {
  jxltran::ParsedCodestream p;
  if (!jxltran::ReadCodestream(cs.data(), cs.size(), &p)) return {};
  std::vector<size_t> b;
  for (const auto& fu : p.frames) b.push_back(fu.original_frame_byte_offset);
  b.push_back(cs.size());
  return b;
}

// Moves split points of |old_cs| to the same place in the structure of
// |new_cs|: a split on a frame boundary stays on that boundary, one inside the
// image header or a frame keeps its offset from where that part starts.
static std::vector<size_t> MapCodestreamCuts(const std::vector<uint8_t>& old_cs,
                                             const std::vector<uint8_t>& new_cs,
                                             const std::vector<size_t>& cuts) {
  const std::vector<size_t> ob = CodestreamBoundaries(old_cs);
  const std::vector<size_t> nb = CodestreamBoundaries(new_cs);
  std::vector<size_t> out;
  size_t prev = 0;
  for (size_t c : cuts) {
    size_t m = std::min(c, new_cs.size());
    if (!ob.empty() && !nb.empty()) {
      const size_t of = ob.size() - 1;  // frame counts
      const size_t nf = nb.size() - 1;
      if (c < ob[0]) {
        m = std::min(c, nb[0]);
      } else {
        for (size_t i = 0; i <= of; ++i) {
          if (c == ob[i]) {
            m = i == of ? new_cs.size() : (i < nf ? nb[i] : new_cs.size());
            break;
          }
          if (i < of && c < ob[i + 1]) {
            m = i < nf ? nb[i] + std::min(c - ob[i], nb[i + 1] - nb[i])
                       : new_cs.size();
            break;
          }
        }
      }
    }
    m = std::max(m, prev);
    out.push_back(m);
    prev = m;
  }
  return out;
}

// Puts |codestream| back into the container. With jxlp boxes, their number,
// positions and counters stay and the split points follow the codestream
// structure (see MapCodestreamCuts), so an edit that is undone gives back the
// original file. Otherwise the codestream goes into one jxlc box.
static void ReplaceCodestreamInBoxes(std::vector<jxltran::JxlBox>* boxes,
                                     const std::vector<uint8_t>& old_cs,
                                     std::vector<uint8_t> codestream) {
  std::vector<size_t> jxlp_at;
  bool has_jxlc = false;
  for (size_t i = 0; i < boxes->size(); ++i) {
    if (memcmp((*boxes)[i].type, "jxlc", 4) == 0) has_jxlc = true;
    if (memcmp((*boxes)[i].type, "jxlp", 4) == 0) jxlp_at.push_back(i);
  }
  const auto counter = [&](size_t i) {
    const std::vector<uint8_t>& d = (*boxes)[i].data;
    return (static_cast<uint32_t>(d[0]) << 24 | d[1] << 16 | d[2] << 8 | d[3]) &
           0x7fffffffu;
  };
  bool keep_jxlp = !jxlp_at.empty() && !has_jxlc;
  size_t old_total = 0;
  for (size_t i : jxlp_at) {
    if ((*boxes)[i].data.size() < 4) keep_jxlp = false;
    old_total += (*boxes)[i].data.size() - 4;
  }
  if (keep_jxlp && old_total == old_cs.size()) {
    std::sort(jxlp_at.begin(), jxlp_at.end(),
              [&](size_t a, size_t b) { return counter(a) < counter(b); });
    std::vector<size_t> cuts;
    size_t acc = 0;
    for (size_t k = 0; k + 1 < jxlp_at.size(); ++k) {
      acc += (*boxes)[jxlp_at[k]].data.size() - 4;
      cuts.push_back(acc);
    }
    cuts = MapCodestreamCuts(old_cs, codestream, cuts);
    cuts.push_back(codestream.size());
    size_t start = 0;
    for (size_t k = 0; k < jxlp_at.size(); ++k) {
      std::vector<uint8_t>& d = (*boxes)[jxlp_at[k]].data;
      d.resize(4);  // keep the counter word, including the last-box flag
      d.insert(d.end(), codestream.begin() + start,
               codestream.begin() + cuts[k]);
      start = cuts[k];
    }
    return;
  }
  boxes->erase(
      std::remove_if(
          boxes->begin(), boxes->end(),
          [](const jxltran::JxlBox& b) {
            return memcmp(b.type, "jxlc", 4) == 0 ||
                   memcmp(b.type, "jxlp", 4) == 0;
          }),
      boxes->end());
  size_t insert_at = 0;
  for (size_t i = 0; i < boxes->size(); ++i) {
    if (memcmp((*boxes)[i].type, "JXL ", 4) == 0 ||
        memcmp((*boxes)[i].type, "ftyp", 4) == 0 ||
        memcmp((*boxes)[i].type, "jxll", 4) == 0) {
      insert_at = i + 1;
    }
  }
  jxltran::JxlBox jxlc;
  memcpy(jxlc.type, "jxlc", 4);
  jxlc.data = std::move(codestream);
  boxes->insert(boxes->begin() + insert_at, std::move(jxlc));
  PatchFtypMinorVersion(boxes, 0);
}

// True while --check_reversible runs the undo command it just printed, so that
// nested run stays quiet about its own undo.
static bool g_running_undo_check = false;

// Metadata boxes as (type, content) pairs, brob-wrapped ones decompressed when
// possible, for comparing what an undo restored.
static std::vector<std::pair<std::string, std::vector<uint8_t>>>
MetadataBoxContents(const std::vector<jxltran::JxlBox>& boxes) {
  std::vector<std::pair<std::string, std::vector<uint8_t>>> out;
  for (const jxltran::JxlBox& b : boxes) {
    static const char* kStructural[] = {"JXL ", "ftyp", "jxll", "jxlc", "jxlp"};
    bool structural = false;
    for (const char* t : kStructural) {
      if (memcmp(b.type, t, 4) == 0) structural = true;
    }
    if (structural) continue;
    std::string type(b.type, 4);
    std::vector<uint8_t> data = b.data;
#ifdef JXLTRAN_HAVE_BROTLI
    std::vector<uint8_t> plain;
    if (type == "brob" && b.data.size() >= 4 &&
        jxltran::BrotliDecompressBuffer(b.data.data() + 4, b.data.size() - 4,
                                        &plain)) {
      type.assign(reinterpret_cast<const char*>(b.data.data()), 4);
      data = std::move(plain);
    }
#endif
    out.emplace_back(std::move(type), std::move(data));
  }
  return out;
}

// Splits a command line as printed by BuildUndoCommandLine (POSIX shell
// quoting: '...', "..." and backslash escapes) back into arguments.
static bool SplitShellCommand(const std::string& s,
                              std::vector<std::string>* out) {
  out->clear();
  std::string cur;
  bool in_word = false;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '\\' && i + 1 < s.size() && s[i + 1] == '\n') {
      ++i;  // Line continuation.
      if (in_word) out->push_back(cur);
      cur.clear();
      in_word = false;
    } else if (c == ' ' || c == '\t' || c == '\n') {
      if (in_word) out->push_back(cur);
      cur.clear();
      in_word = false;
    } else if (c == '\'') {
      const size_t end = s.find('\'', i + 1);
      if (end == std::string::npos) return false;
      cur.append(s, i + 1, end - i - 1);
      i = end;
      in_word = true;
    } else if (c == '"') {
      size_t j = i + 1;
      for (; j < s.size() && s[j] != '"'; ++j) {
        if (s[j] == '\\' && j + 1 < s.size()) ++j;
        cur.push_back(s[j]);
      }
      if (j >= s.size()) return false;
      i = j;
      in_word = true;
    } else if (c == '\\' && i + 1 < s.size()) {
      cur.push_back(s[++i]);
      in_word = true;
    } else {
      cur.push_back(c);
      in_word = true;
    }
  }
  if (in_word) out->push_back(cur);
  return true;
}

// True if |w| can be printed without shell quoting.
static bool ShellSafeWord(const std::string& w) {
  if (w.empty()) return false;
  for (char c : w) {
    const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                    (c >= '0' && c <= '9') || strchr("._/+=:,@%-", c) != nullptr;
    if (!ok) return false;
  }
  return true;
}

static std::string ShellSingleQuote(const std::string& w) {
  std::string out = "'";
  for (char c : w) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out.push_back(c);
    }
  }
  out.push_back('\'');
  return out;
}

// Quotes |w| only when needed; for --name=value only the value is quoted.
static std::string ShellWord(const std::string& w) {
  if (ShellSafeWord(w)) return w;
  const size_t eq = w.find('=');
  if (w.compare(0, 2, "--") == 0 && eq != std::string::npos &&
      ShellSafeWord(w.substr(0, eq + 1))) {
    return w.substr(0, eq + 1) + ShellSingleQuote(w.substr(eq + 1));
  }
  return ShellSingleQuote(w);
}

// Turns BuildUndoCommandLine's "PROG OUT [options] RESTORED" into
// "jxltran OUT RESTORED options...": one line if it fits, otherwise one
// option per line with shell continuations, so it can be pasted as is.
static bool FormatUndoCommand(const std::string& raw, std::string* out) {
  std::vector<std::string> w;
  if (!SplitShellCommand(raw, &w) || w.size() < 3) return false;
  const size_t slash = w[0].find_last_of('/');
  if (slash != std::string::npos) w[0] = w[0].substr(slash + 1);
  std::string restored = w.back();
  w.pop_back();
  w.insert(w.begin() + 2, restored);
  std::string one;
  for (size_t i = 0; i < w.size(); ++i) {
    if (i) one += ' ';
    one += ShellWord(w[i]);
  }
  constexpr size_t kMaxLine = 100;
  if (one.size() + strlen("reversible_undo: ") <= kMaxLine) {
    *out = one;
    return true;
  }
  std::string multi;
  for (size_t i = 0; i < w.size(); ++i) {
    if (i) multi += (i < 3) ? " " : " \\\n    ";
    multi += ShellWord(w[i]);
  }
  *out = multi;
  return true;
}

static int RunJxltran(int argc, const char* argv[]);

int main(int argc, const char* argv[]) { return RunJxltran(argc, argv); }

static int RunJxltran(int argc, const char* argv[]) {
  Args args;
  jpegxl::tools::CommandLineParser cmdline;
  args.AddCommandLineOptions(&cmdline);

  if (!cmdline.Parse(argc, argv)) {
    fprintf(stderr, "Use '%s -h' for more information.\n", argv[0]);
    return 1;
  }
  if (cmdline.HelpFlagPassed() || !args.file_in) {
    cmdline.PrintHelp();
    return 0;
  }
  if (args.group_order_list.set) {
    if (args.group_order != jxltran::TocGroupOrderCli::kKeep &&
        args.group_order != jxltran::TocGroupOrderCli::kCustom) {
      fprintf(stderr,
              "jxltran: --group_order_list only goes with --group_order=custom "
              "(or no --group_order)\n");
      return 1;
    }
    args.group_order = jxltran::TocGroupOrderCli::kCustom;
  } else if (args.group_order == jxltran::TocGroupOrderCli::kCustom) {
    fprintf(stderr,
            "jxltran: --group_order=custom needs --group_order_list=G,G,...\n");
    return 1;
  }
  const bool meta_extract = args.extract_exif != nullptr ||
                            args.extract_xmp != nullptr ||
                            args.extract_jumbf != nullptr;
  const bool meta_set = args.set_exif != nullptr || args.set_xmp != nullptr ||
                         args.set_jumbf != nullptr;
  if (args.lf_global_scale_unpad.set && !args.NeedsLfGlobalScale() &&
      !args.NeedsSetLfChanCorr()) {
    fprintf(stderr,
            "jxltran: --lf-global-unpad requires --lf-global-scale or "
            "--set-lf-chan-corr\n");
    return 1;
  }
  if (args.GabOptionCount() > 1) {
    fprintf(stderr,
            "jxltran: use at most one of --gab-blur, --gab-sharpen, "
            "--gab-weights\n");
    return 1;
  }
  if (args.frames.set && !args.keep_listed_frames &&
      args.GabOptionCount() == 0 &&
      !args.NeedsPhotonNoiseAny() && !args.NeedsLfDcQuantMul() &&
      !args.NeedsSetLfDcQuant() &&
      !args.NeedsLfQuantRegionEdit() &&
      !args.NeedsSplinesSet() &&
      !args.NeedsClearSplinesFrames() && !args.NeedsLfGlobalChunk0TailTrim() &&
      !args.NeedsSetSplineBits() &&
      args.group_order == jxltran::TocGroupOrderCli::kKeep &&
      !args.NeedsEpfIters() && !args.NeedsEpfAmpScale() &&
      !args.NeedsEpfUniformity() && !args.NeedsLfSmoothing() &&
      !args.NeedsLoopFilter() &&
      !args.NeedsSetFrameBlends() &&
      !args.NeedsSetFrameDurations() && !args.NeedsSetFrameNames() &&
      !args.NeedsSetFrameTypes() && !args.NeedsSetFrameRegions()) {
    fprintf(stderr,
            "jxltran: --frames requires at least one of --gab-blur, "
            "--gab-sharpen, --gab-weights, --set-epf-iters, "
            "--set-lf-smoothing, --set-loop-filter, "
            "--set-epf-amplitude-scale, --set-epf-uniformity, "
            "--set-photon-noise-iso, --set-photon-noise-weights, "
            "--lf-dc-quant-mul, --set-lf-dc-quant, --lf-global-scale, "
            "--set-splines-from, --clear-splines-frames, --set-spline-bits, "
            "--lf-global-chunk0-tail-trim-bytes, --set-frame-names, "
            "--set-frame-types, --set-frame-region, or a\n"
            "non-default --group_order\n");
    return 1;
  }
  if (args.keep_frames.set && !args.keep_listed_frames) {
    fprintf(stderr,
            "jxltran: --keep-frames is only valid together with "
            "--keep-listed-frames\n");
    return 1;
  }
  if (args.keep_listed_frames) {
    if (!args.keep_frames.set && !args.frames.set) {
      fprintf(stderr,
              "jxltran: --keep-listed-frames requires --keep-frames or --frames\n");
      return 1;
    }
    if (!args.file_out) {
      fprintf(stderr,
              "jxltran: --keep-listed-frames requires an OUTPUT file\n");
      return 1;
    }
  }
  if (args.append_jxl && !args.file_out) {
    fprintf(stderr, "jxltran: --append-jxl requires OUTPUT.\n");
    return 1;
  }
  if (args.append_dummy_tail && !args.file_out) {
    fprintf(stderr, "jxltran: --append-dummy-tail requires OUTPUT.\n");
    return 1;
  }
  if (args.append_jxl_skip_compat_check && !args.append_jxl) {
    fprintf(stderr,
            "jxltran: --append-jxl-skip-compat-check requires --append-jxl\n");
    return 1;
  }
  if (args.append_dummy_tail && args.append_jxl) {
    fprintf(stderr,
            "jxltran: do not combine --append-dummy-tail with --append-jxl\n");
    return 1;
  }
  if (args.NeedsSplinesSet() && args.NeedsClearSplinesFrames()) {
    fprintf(stderr,
            "jxltran: do not combine --set-splines-from with "
            "--clear-splines-frames\n");
    return 1;
  }
  if (args.NeedsTocPermutation() &&
      args.group_order != jxltran::TocGroupOrderCli::kKeep) {
    fprintf(stderr,
            "jxltran: do not combine --toc-permutation with --group_order\n");
    return 1;
  }
  if (args.NeedsSplinesSet() && args.NeedsSetSplineBits()) {
    fprintf(stderr,
            "jxltran: do not combine --set-splines-from with "
            "--set-spline-bits\n");
    return 1;
  }
  if (args.NeedsSetSplineBits() && args.NeedsClearSplinesFrames()) {
    for (const auto& e : args.set_spline_bits.entries) {
      if (std::binary_search(args.clear_splines_frames.indices.begin(),
                             args.clear_splines_frames.indices.end(), e.frame)) {
        fprintf(stderr,
                "jxltran: frame %" PRIuS " is in both --clear-splines-frames "
                "and --set-spline-bits\n",
                e.frame);
        return 1;
      }
    }
  }
  if (args.NeedsLfGlobalChunk0TailTrim() && !args.NeedsClearSplinesFrames() &&
      !args.NeedsSetSplineBits() && !args.NeedsLfGlobalScale()) {
    fprintf(stderr,
            "jxltran: --lf-global-chunk0-tail-trim-bytes requires "
            "--clear-splines-frames, --set-spline-bits or --lf-global-scale in "
            "the same invocation\n");
    return 1;
  }
  if (args.NeedsLfGlobalChunk0TailTrim() &&
      (args.NeedsClearSplinesFrames() || args.NeedsSetSplineBits())) {
    for (const auto& pr : args.lf_chunk0_tail_trim.pairs) {
      bool listed = std::binary_search(args.clear_splines_frames.indices.begin(),
                                       args.clear_splines_frames.indices.end(),
                                       pr.first);
      for (const auto& e : args.set_spline_bits.entries) {
        listed = listed || e.frame == pr.first;
      }
      if (!listed) {
        fprintf(stderr,
                "jxltran: --lf-global-chunk0-tail-trim-bytes: frame %" PRIuS
                " must appear in --clear-splines-frames or --set-spline-bits\n",
                pr.first);
        return 1;
      }
    }
  }
  if ((args.extract_exif && args.set_exif) ||
      (args.extract_xmp && args.set_xmp) ||
      (args.extract_jumbf && args.set_jumbf)) {
    fprintf(stderr,
            "jxltran: cannot combine --extract-* and --set-* for the same "
            "metadata type.\n");
    return 1;
  }
  if (args.set_orientation != 0 && args.rel_orientation != 0) {
    fprintf(stderr,
            "jxltran: use only one of --set-orientation and "
            "--set-orientation-relative\n");
    return 1;
  }
  if (args.info && args.info_structure) {
    fprintf(stderr,
            "jxltran: use only one of --info and --info-structure.\n");
    return 1;
  }
  if ((args.info || args.info_structure || args.extract_icc ||
        args.extract_splines || meta_extract) &&
      args.file_out) {
    fprintf(stderr,
            "jxltran: --info, --info-structure, and --extract-* options do not "
            "take an output file; omit OUTPUT.\n");
    return 1;
  }
  if ((args.info || args.info_structure || args.extract_icc ||
        args.extract_splines || meta_extract) &&
      InfoModeUsesNonDefaultOptions(args)) {
    fprintf(stderr,
            "jxltran: --info, --info-structure, and --extract-* cannot be "
            "combined with other options (only optional -v/--verbose).\n");
    return 1;
  }
  if (meta_set &&
      (args.info || args.info_structure || args.extract_icc || meta_extract)) {
    fprintf(stderr,
            "jxltran: --set-exif/--set-xmp/--set-jumbf cannot be combined with "
            "--info, --info-structure, --extract-icc, or --extract-exif/xmp/"
            "jumbf.\n");
    return 1;
  }
  if (meta_set && !args.file_out) {
    fprintf(stderr,
            "jxltran: --set-exif, --set-xmp, and --set-jumbf require OUTPUT.\n");
    return 1;
  }
  if (args.check_reversible && !args.file_out) {
    fprintf(stderr,
            "jxltran: --check_reversible requires an OUTPUT file argument\n");
    return 1;
  }
  if (args.opsin_inverse && !args.NeedsOpsinSliderArgs() &&
      !(args.saturation.set &&
        args.saturation_method != SaturationMethod::kDequant)) {
    fprintf(stderr,
            "jxltran: --opsin-inverse requires at least one of --opsin-exposure, "
            "--opsin-temperature, --opsin-tint, --opsin-hue, --saturation\n");
    return 1;
  }
  if (args.saturation.set &&
      args.saturation_method == SaturationMethod::kOpsin && args.frames.set) {
    fprintf(stderr,
            "jxltran: --saturation-method=opsin changes the image header, so it "
            "applies to all frames; it cannot be combined with --frames\n");
    return 1;
  }

  if (args.photon_iso.set && args.photon_weights != nullptr) {
    fprintf(stderr,
            "jxltran: use only one of --set-photon-noise-iso and "
            "--set-photon-noise-weights\n");
    return 1;
  }

  if (!args.info && !args.info_structure && !args.file_out &&
      !args.extract_icc && !args.extract_splines && !meta_extract) {
    fprintf(stderr, "No output file specified.\n");
    return 1;
  }
  jxltran::GabArgs gab_args{};
  if (args.gab_blur) {
    if (!ParseGabBlur(args.gab_blur, &gab_args)) return 1;
  } else if (args.gab_sharpen) {
    if (!ParseGabSharpen(args.gab_sharpen, &gab_args)) return 1;
  } else if (args.gab_weights) {
    if (!ParseGabWeights(args.gab_weights, &gab_args)) return 1;
  }

  jxltran::TraceInit(args.verbose ? stderr : nullptr);

  std::vector<uint8_t> input;
  if (!ReadFile(args.file_in, &input)) return 1;

  bool is_container = jxltran::IsJxlContainer(input.data(), input.size());
  const bool input_was_container = is_container;
  bool is_codestream = jxltran::IsJxlCodestream(input.data(), input.size());

  if (!is_container && !is_codestream) {
    fprintf(stderr, "Input file is not a JPEG XL file.\n");
    return 1;
  }

  // Parse boxes if input is a container; otherwise |codestream| holds the raw
  // bytes and |boxes| stays empty.
  std::vector<jxltran::JxlBox> boxes;
  std::vector<uint8_t> codestream;
  if (is_container) {
    if (!jxltran::ParseBoxes(input.data(), input.size(), &boxes)) return 1;
  } else {
    codestream = input;
  }
  // For --check_reversible: the restored file's metadata boxes are compared
  // with these.
  const std::vector<jxltran::JxlBox> input_boxes = boxes;
  // A last box with size 0 ("extends to end of file") is written back that way
  // when the output ends with a box of the same type.
  const bool input_last_box_to_eof =
      !boxes.empty() && boxes.back().header_size == 8 &&
      input.size() >= boxes.back().file_offset + 4 &&
      input[boxes.back().file_offset] == 0 &&
      input[boxes.back().file_offset + 1] == 0 &&
      input[boxes.back().file_offset + 2] == 0 &&
      input[boxes.back().file_offset + 3] == 0;
  char input_last_box_type[4] = {0, 0, 0, 0};
  if (input_last_box_to_eof) memcpy(input_last_box_type, boxes.back().type, 4);

  if (meta_set && !input_was_container) {
    jxltran::JxlBox jxl_magic;
    memcpy(jxl_magic.type, "JXL ", 4);
    jxl_magic.data.assign({0x0d, 0x0a, 0x87, 0x0a});
    jxltran::JxlBox ftyp;
    memcpy(ftyp.type, "ftyp", 4);
    ftyp.data.assign({'j', 'x', 'l', ' ', 0, 0, 0, 0, 'j', 'x', 'l', ' '});
    jxltran::JxlBox jxlc;
    memcpy(jxlc.type, "jxlc", 4);
    jxlc.data = std::move(codestream);
    boxes.push_back(std::move(jxl_magic));
    boxes.push_back(std::move(ftyp));
    boxes.push_back(std::move(jxlc));
    is_container = true;
  }

  if (args.info || args.info_structure || args.extract_icc ||
      args.extract_splines || meta_extract) {
    if (meta_extract && !input_was_container) {
      fprintf(stderr,
              "jxltran: --extract-exif, --extract-xmp, and --extract-jumbf "
              "require a JXL container input.\n");
      return 1;
    }
    if (args.info || args.info_structure || args.extract_icc ||
        args.extract_splines) {
      std::vector<uint8_t> cs;
      if (input_was_container) {
        if (!jxltran::ReassembleCodestream(boxes, &cs)) return 1;
      } else {
        cs = std::move(codestream);
      }
      jxltran::ParsedCodestream parsed;
      if (!jxltran::ReadCodestream(cs.data(), cs.size(), &parsed)) return 1;
      if (args.extract_icc) {
        if (!parsed.image.metadata.colour_encoding.want_icc) {
          fprintf(stderr,
                  "jxltran: codestream has no embedded ICC profile "
                  "(colour_encoding.want_icc is false).\n");
          return 1;
        }
        if (!IccBytesLookLikeIcc1(parsed.image.icc_bytes)) {
          fprintf(stderr,
                  "jxltran: embedded ICC could not be expanded to a valid ICC.1 "
                  "profile (internal ICC codec mismatch).\n");
          return 1;
        }
        if (!WriteFile(args.extract_icc, parsed.image.icc_bytes)) return 1;
      }
      if (args.extract_splines) {
        std::string text;
        const std::vector<size_t>* fsel =
            args.frames.set ? &args.frames.indices : nullptr;
        if (!jxltran::SplinesTextFromCodestream(parsed, fsel, &text)) {
          fprintf(stderr,
                  "jxltran: no spline text to write (no matching frames with "
                  "splines, or parse error).\n");
          return 1;
        }
        std::vector<uint8_t> bytes(text.begin(), text.end());
        if (!WriteFile(args.extract_splines, bytes)) return 1;
      }
      if (args.info_structure) {
        jxltran::PrintBitstreamStructureJson(
            stdout, input.data(), input.size(), boxes, input_was_container,
            parsed, cs.size());
      }
      if (args.info) {
        PrintJxlInfoStdout(parsed);
        // The orientation tag in the Exif box: for a recompressed JPEG, what
        // the reconstructed JPEG says.
        bool exif_present = false;
        bool exif_brob_unreadable = false;
        uint32_t exif_orient = 1;
        if (is_container &&
            jxltran::ContainerExifOrientation(boxes, &exif_present,
                                              &exif_orient,
                                              &exif_brob_unreadable)) {
          if (exif_present) {
            printf("exif_box_orientation: %u\n", exif_orient);
          } else {
            printf("exif_box_orientation: none\n");
          }
        } else if (exif_brob_unreadable) {
          printf("exif_box_orientation: unknown (brob, no brotli)\n");
        }
        if (args.verbose) {
          jxltran::PrintCodestreamTocLayoutVerbose(stdout, parsed);
        }
      }
    }
    if (meta_extract) {
      std::vector<uint8_t> payload;
      if (args.extract_exif) {
        if (!jxltran::ExtractMetadataPayloadToBuffer(boxes, "Exif", &payload)) {
          return 1;
        }
        if (!WriteFile(args.extract_exif, payload)) return 1;
      }
      if (args.extract_xmp) {
        if (!jxltran::ExtractMetadataPayloadToBuffer(boxes, "xml ", &payload)) {
          return 1;
        }
        if (!WriteFile(args.extract_xmp, payload)) return 1;
      }
      if (args.extract_jumbf) {
        if (!jxltran::ExtractMetadataPayloadToBuffer(boxes, "jumb", &payload)) {
          return 1;
        }
        if (!WriteFile(args.extract_jumbf, payload)) return 1;
      }
    }
    return 0;
  }

  // ── Apply strip ───────────────────────────────────────────────────────────
  // Only strips that actually remove a box matter (for reversibility).
  uint32_t strip_removed = 0;
  if (args.strip != 0) {
    static const struct {
      uint32_t flag;
      const char* name;
    } kStripNames[] = {{jxltran::kStripExif, "exif"},
                       {jxltran::kStripXmp, "xmp"},
                       {jxltran::kStripJumbf, "jumbf"},
                       {jxltran::kStripJbrd, "jbrd"},
                       {jxltran::kStripAll, "all"}};
    for (const auto& sn : kStripNames) {
      if (args.strip == jxltran::kStripAll
              ? sn.flag != jxltran::kStripAll
              : (args.strip & sn.flag) == 0 || sn.flag == jxltran::kStripAll) {
        continue;
      }
      const size_t before = boxes.size();
      if (is_container) jxltran::StripBoxesByType(&boxes, sn.flag);
      if (boxes.size() != before) {
        strip_removed |= sn.flag;
      } else if (!g_running_undo_check) {
        fprintf(stderr,
                "jxltran: warning: --strip=%s: the input has no such metadata; "
                "nothing stripped\n",
                sn.name);
      }
    }
  }

  // ── Apply brob transform ──────────────────────────────────────────────────
  if (is_container && args.brob.mode != jxltran::BrobOpt::kAsIs) {
#ifdef JXLTRAN_HAVE_BROTLI
    if (args.brob.mode == jxltran::BrobOpt::kDecompress) {
      if (!jxltran::DecompressBrobBoxes(&boxes)) return 1;
    } else {
      if (!jxltran::CompressMetadataBoxes(&boxes, args.brob.types)) return 1;
    }
#else
    fprintf(stderr,
            "jxltran was compiled without brotli support; "
            "--brob=%s is not available.\n",
            args.brob.mode == jxltran::BrobOpt::kCompress ? "compress"
                                                          : "decompress");
    return 1;
#endif
  }

  // ── Apply jxlp transform ─────────────────────────────────────────────────
  if (is_container && args.jxlp != JxlpOpt::kAsIs) {
    if (args.jxlp == JxlpOpt::kSort) {
      if (!jxltran::SortJxlpBoxes(&boxes)) return 1;
      PatchFtypMinorVersion(&boxes, 0);
    } else {  // kMerge
      if (!jxltran::MergeJxlpBoxes(&boxes)) return 1;
      PatchFtypMinorVersion(&boxes, 0);
    }
  }

  // ── Apply box ordering ────────────────────────────────────────────────────
  if (is_container && args.box_order.order != jxltran::BoxOrder::kAsIs) {
    jxltran::ReorderBoxes(&boxes, args.box_order.order, args.box_order.types);
  }

  if (is_container) {
    if (args.set_exif) {
      std::vector<uint8_t> payload;
      if (!ReadFile(args.set_exif, &payload)) return 1;
      jxltran::ReplaceMetadataBox(&boxes, "Exif", std::move(payload));
    }
    if (args.set_xmp) {
      std::vector<uint8_t> payload;
      if (!ReadFile(args.set_xmp, &payload)) return 1;
      jxltran::ReplaceMetadataBox(&boxes, "xml ", std::move(payload));
    }
    if (args.set_jumbf) {
      std::vector<uint8_t> payload;
      if (!ReadFile(args.set_jumbf, &payload)) return 1;
      jxltran::ReplaceMetadataBox(&boxes, "jumb", std::move(payload));
    }
  }

  if (args.append_jxl || args.append_dummy_tail) {
    std::vector<uint8_t> append_cs;
    if (args.append_dummy_tail) {
      append_cs = jxltran::BuiltinAppendDummyTailCodestream();
    } else {
      std::vector<uint8_t> append_file;
      if (!ReadFile(args.append_jxl, &append_file)) return 1;
      const bool append_is_cont =
          jxltran::IsJxlContainer(append_file.data(), append_file.size());
      const bool append_is_raw =
          jxltran::IsJxlCodestream(append_file.data(), append_file.size());
      if (!append_is_cont && !append_is_raw) {
        fprintf(stderr, "jxltran: --append-jxl: not a JPEG XL file\n");
        return 1;
      }
      std::vector<jxltran::JxlBox> append_boxes;
      if (append_is_cont) {
        if (!jxltran::ParseBoxes(append_file.data(), append_file.size(),
                                 &append_boxes)) {
          return 1;
        }
        if (!jxltran::ReassembleCodestream(append_boxes, &append_cs)) return 1;
      } else {
        append_cs = std::move(append_file);
      }
    }

    std::vector<uint8_t> primary_cs;
    if (is_container) {
      if (!jxltran::ReassembleCodestream(boxes, &primary_cs)) return 1;
    } else {
      primary_cs = codestream;
    }

    const bool skip_header_compat =
        args.append_dummy_tail || args.append_jxl_skip_compat_check;
    std::string append_err;
    std::vector<uint8_t> merged_cs;
    if (!jxltran::AppendCodestreamMerge(primary_cs, append_cs, &merged_cs,
                                        &append_err, skip_header_compat)) {
      const char* append_label =
          args.append_dummy_tail ? "--append-dummy-tail" : "--append-jxl";
      fprintf(stderr, "jxltran: %s: %s\n", append_label, append_err.c_str());
      return 1;
    }
    if (is_container) {
      ReplaceCodestreamInBoxes(&boxes, primary_cs, std::move(merged_cs));
    } else {
      codestream = std::move(merged_cs);
    }
  }

  // ── Codestream transforms (read → mutate ParsedCodestream → write)
  // ───────────
  jxltran::UndoRecorder undo_rec;
  std::vector<uint8_t> codestream_before_transform;
  if (args.file_out) {
    const bool meta_set_cur = args.set_exif != nullptr ||
                               args.set_xmp != nullptr ||
                               args.set_jumbf != nullptr;
    if (!jxltran::ArgsBoxPipelineReversibleForUndo(
            strip_removed != 0, args.jxlp != JxlpOpt::kAsIs,
            args.box_order.order != jxltran::BoxOrder::kAsIs,
            args.brob.mode != jxltran::BrobOpt::kAsIs,
            args.append_jxl != nullptr, meta_set_cur)) {
      undo_rec.SetBoxPipelineNotReversible(
          "strip/jxlp/box-order/brob/append-jxl/metadata");
    }
    if (args.container == ContainerOpt::kNo && is_container &&
        jxltran::HasMetadataBoxes(boxes)) {
      undo_rec.SetBoxPipelineNotReversible(
          "--container=no drops metadata boxes");
    }
    if ((args.NeedsClearSplinesFrames() || args.NeedsSetSplineBits()) &&
        args.NeedsLfGlobalChunk0TailTrim()) {
      undo_rec.SetCodestreamNotReversible(
          "--lf-global-chunk0-tail-trim-bytes (undo helper)");
    }
    if (args.NeedsSetFrameDurations() && args.NeedsKeepListedFrames()) {
      undo_rec.SetCodestreamNotReversible(
          "--set-frame-durations with --keep-listed-frames: undo frame indices "
          "would refer to the pre-reorder codestream");
    }
  }

  const bool needs_codestream_transform =
      args.NeedsHeaderMod() || args.crop.set || args.GabOptionCount() > 0 ||
      args.NeedsPhotonNoiseAny() || args.NeedsLfDcQuantMul() ||
      args.NeedsSetLfDcQuant() ||
      args.NeedsLfQuantRegionEdit() || args.NeedsSplinesSet() ||
      args.NeedsClearSplinesFrames() || args.NeedsLfGlobalChunk0TailTrim() ||
      args.NeedsSetSplineBits() || args.NeedsTocPermutation() ||
      args.NeedsEpfIters() || args.NeedsEpfAmpScale() ||
      args.NeedsEpfUniformity() || args.NeedsLfSmoothing() ||
      args.NeedsLoopFilter() ||
      args.group_order != jxltran::TocGroupOrderCli::kKeep ||
      args.NeedsOpsinAdjust() || args.NeedsSetOpsin() ||
      args.NeedsKeepListedFrames() ||
      args.NeedsSetFrameBlends() || args.NeedsSetFrameDurations() ||
      args.NeedsSetFrameNames() || args.NeedsSetFrameTypes() ||
      args.NeedsSetFrameRegions();
  if (args.file_out && args.check_reversible && !needs_codestream_transform) {
    if (is_container) {
      if (!jxltran::ReassembleCodestream(boxes, &codestream_before_transform)) {
        return 1;
      }
    } else {
      codestream_before_transform = codestream;
    }
  }
  if (needs_codestream_transform) {
    if (args.file_out) {
      if (is_container) {
        if (!jxltran::ReassembleCodestream(boxes, &codestream_before_transform)) {
          return 1;
        }
      } else {
        codestream_before_transform = codestream;
      }
    }
    // JPEG reconstruction data kept in the output (after --strip).
    const bool keeps_jbrd =
        is_container &&
        std::any_of(boxes.begin(), boxes.end(), [](const jxltran::JxlBox& b) {
          return memcmp(b.type, "jbrd", 4) == 0;
        });
    uint32_t orientation_in = 1;
    uint32_t orientation_out = 1;
    auto transform_codestream = [&](std::vector<uint8_t>* cs) -> bool {
      const uint8_t* orig_bytes = cs->data();
      const size_t orig_size = cs->size();
      jxltran::ParsedCodestream parsed;
      if (!jxltran::ReadCodestream(orig_bytes, orig_size, &parsed)) {
        return false;
      }
      const jxltran::ImageMetadata metadata_before = parsed.image.metadata;
      std::vector<jxltran::FrameHeader> frame_headers_before;
      for (const jxltran::FramedUnit& fu : parsed.frames) {
        frame_headers_before.push_back(fu.frame);
      }
      const uint32_t canvas_w_before = parsed.image.size.width;
      const uint32_t canvas_h_before = parsed.image.size.height;
      if (args.file_out) {
        undo_rec.CapturePreHeader(parsed);
        if (args.frames.set) {
          undo_rec.SetSelectiveFramesCopy(args.frames.indices);
        }
      }
      if (args.tps.set &&
          !ResolveTpsPercentFromMetadata(parsed.image.metadata, &args.tps)) {
        return false;
      }
      bool wrote_anything = args.NeedsHeaderMod();
      uint32_t input_orient_for_crop = parsed.image.metadata.orientation;
      if (input_orient_for_crop < 1 || input_orient_for_crop > 8) {
        input_orient_for_crop = 1;
      }
      orientation_in = input_orient_for_crop;
      const uint32_t input_sw_for_crop = parsed.image.size.width;
      const uint32_t input_sh_for_crop = parsed.image.size.height;
      if (args.NeedsHeaderMod()) {
        jxltran::HeaderMod mod;
        if (args.set_orientation != 0) {
          mod.set_orientation = args.set_orientation;
        } else if (args.rel_orientation != 0) {
          uint32_t cur = parsed.image.metadata.orientation;
          if (cur < 1 || cur > 8) cur = 1;
          mod.set_orientation = jxltran::ComposeExifOrientationAfter(
              cur, args.rel_orientation);
        } else {
          mod.set_orientation = 0;
        }
        mod.set_bits_per_sample = args.set_bits_per_sample;
        if (args.main_float.set) {
          mod.set_main_float_sample = true;
          mod.main_float_sample = (args.main_float.value != 0);
        }
        if (args.main_exp.set) {
          mod.set_main_exp_bits = true;
          mod.main_exp_bits = args.main_exp.value;
        }
        mod.have_set_num_loops = args.num_loops.set;
        mod.set_num_loops = args.num_loops.value;
        mod.have_set_tps = args.tps.set;
        mod.set_tps_numerator = args.tps.numerator;
        mod.set_tps_denominator = args.tps.denominator;
        mod.have_set_intensity_target = args.intensity_target.set;
        mod.intensity_target_to_default_bundle =
            args.intensity_target.to_default_bundle;
        mod.intensity_target_nits = args.intensity_target.nits;
        for (const std::string& spec : args.set_extra_channel_specs) {
          jxltran::ExtraChannelHeaderPatch ep;
          if (!ParseOneExtraChannelPatch(spec.c_str(), &ep)) return false;
          mod.extra_channel_patches.push_back(std::move(ep));
        }
        if (args.file_out && !mod.extra_channel_patches.empty()) {
          undo_rec.NoteExtraChannelHeaderBeforeApply(parsed,
                                                     mod.extra_channel_patches);
        }
        if (!jxltran::ApplyHeaderMod(&parsed, mod)) return false;
      }
      if (args.file_out) {
        const bool hdr_undo_fields =
            args.set_orientation != 0 || args.rel_orientation != 0 ||
            args.set_bits_per_sample != 0 || args.main_float.set ||
            args.main_exp.set || args.num_loops.set ||
            args.tps.set || args.intensity_target.set;
        if (hdr_undo_fields) {
          uint32_t orient_after = parsed.image.metadata.orientation;
          if (orient_after < 1 || orient_after > 8) orient_after = 1;
          undo_rec.NoteHeaderChanges(
              args.set_orientation != 0, args.rel_orientation != 0,
              orient_after,
              args.set_bits_per_sample != 0 || args.main_float.set ||
                  args.main_exp.set,
              args.num_loops.set,
              args.tps.set, args.intensity_target.set);
        }
      }
      // --saturation: opsin matrix for XYB (all frames), dequantization
      // otherwise (and when restricted to --frames).
      const bool sat_opsin =
          args.NeedsSaturation() &&
          (args.saturation_method == SaturationMethod::kOpsin ||
           (args.saturation_method == SaturationMethod::kAuto &&
            parsed.image.metadata.xyb_encoded && !args.frames.set));
      const bool sat_dequant = args.NeedsSaturation() && !sat_opsin;
      if (sat_dequant && !parsed.image.metadata.xyb_encoded &&
          std::none_of(parsed.frames.begin(), parsed.frames.end(),
                       [](const jxltran::FramedUnit& fu) {
                         return fu.frame.encoding == jxltran::kFrameEncVarDCT;
                       })) {
        fprintf(stderr,
                "jxltran: --saturation: not supported for non-XYB Modular "
                "images (e.g. lossless RGB): the numbers are the image, there "
                "is no colour transform or dequantization to adjust\n");
        return false;
      }
      // --set-frame-types in two steps, mirrored: turning a reference-only
      // frame into a regular / skip-progressive one happens before the per-frame
      // edits below (which only touch such frames), every other type change
      // after them. So an undo, which restores the frame types with the same
      // pipeline, gets its frames back before it restores their loop filter,
      // photon noise, LF dequantization, region or group order.
      std::vector<jxltran::FrameTypeChange> frame_types_early;
      std::vector<jxltran::FrameTypeChange> frame_types_late;
      if (args.NeedsSetFrameTypes()) {
        for (const auto& ch : args.set_frame_types.pairs) {
          const bool to_regular =
              ch.frame_index < parsed.frames.size() &&
              parsed.frames[ch.frame_index].frame.frame_type ==
                  jxltran::kFrameTypeReferenceOnly &&
              (ch.new_type == jxltran::kFrameTypeRegular ||
               ch.new_type == jxltran::kFrameTypeSkipProgressive);
          (to_regular ? frame_types_early : frame_types_late).push_back(ch);
        }
      }
      const auto apply_frame_types =
          [&](const std::vector<jxltran::FrameTypeChange>& changes) {
            if (changes.empty()) return true;
            if (args.file_out) {
              for (const auto& ch : changes) {
                undo_rec.NoteFrameTypeBeforeChange(parsed, ch.frame_index);
              }
            }
            if (!jxltran::ApplySetFrameTypes(&parsed, changes)) return false;
            wrote_anything = true;
            return true;
          };
      if (!apply_frame_types(frame_types_early)) return false;
      const std::string opsin_spec_before =
          jxltran::OpsinSpecOf(parsed.image.metadata);
      if (args.NeedsOpsinAdjust() || sat_opsin) {
        jxltran::OpsinAdjustParams oa;
        oa.undo_inverse = args.opsin_inverse;
        if (sat_opsin) oa.saturation = args.saturation.value;
        if (args.opsin_exposure.set) oa.exposure_ev = args.opsin_exposure.value;
        if (args.opsin_temperature.set) {
          oa.temperature = args.opsin_temperature.value;
        }
        if (args.opsin_tint.set) oa.tint = args.opsin_tint.value;
        if (args.opsin_hue.set) oa.hue = args.opsin_hue.value;
        if (args.opsin_bias_x.set) {
          oa.opsin_bias_xyb[0].set = true;
          oa.opsin_bias_xyb[0].value = args.opsin_bias_x.value;
        }
        if (args.opsin_bias_y.set) {
          oa.opsin_bias_xyb[1].set = true;
          oa.opsin_bias_xyb[1].value = args.opsin_bias_y.value;
        }
        if (args.opsin_bias_b.set) {
          oa.opsin_bias_xyb[2].set = true;
          oa.opsin_bias_xyb[2].value = args.opsin_bias_b.value;
        }
        if (args.opsin_quant_bias_0.set) {
          oa.quant_bias_delta[0].set = true;
          oa.quant_bias_delta[0].value = args.opsin_quant_bias_0.value;
        }
        if (args.opsin_quant_bias_1.set) {
          oa.quant_bias_delta[1].set = true;
          oa.quant_bias_delta[1].value = args.opsin_quant_bias_1.value;
        }
        if (args.opsin_quant_bias_2.set) {
          oa.quant_bias_delta[2].set = true;
          oa.quant_bias_delta[2].value = args.opsin_quant_bias_2.value;
        }
        if (args.opsin_quant_bias_3.set) {
          oa.quant_bias_delta[3].set = true;
          oa.quant_bias_delta[3].value = args.opsin_quant_bias_3.value;
        }
        bool opsin_changed = false;
        if (!jxltran::ApplyOpsinAdjust(&parsed, oa, &opsin_changed)) {
          return false;
        }
        if (opsin_changed) wrote_anything = true;
        if (sat_opsin && !g_running_undo_check) {
          fprintf(stderr, "jxltran: saturation: opsin matrix x%g%s\n",
                  static_cast<double>(args.saturation.value),
                  opsin_changed || std::fabs(args.saturation.value - 1.f) < 1e-6f
                      ? ""
                      : " (too small to change the F16 matrix)");
        }
      }
      if (args.NeedsSetOpsin()) {
        if (!jxltran::ApplySetOpsin(&parsed, args.set_opsin)) return false;
        wrote_anything = true;
      }
      if (args.file_out &&
          (args.NeedsOpsinAdjust() || sat_opsin || args.NeedsSetOpsin())) {
        undo_rec.NoteOpsinRestore(opsin_spec_before,
                                  jxltran::OpsinSpecOf(parsed.image.metadata));
      }
      if (args.set_frame_regions.set) {
        for (const auto& pr : args.set_frame_regions.pairs) {
          if (args.file_out &&
              !undo_rec.CaptureFrameRegionBeforeMove(parsed, pr.first,
                                                     input_orient_for_crop)) {
            return false;
          }
          const CropArg& cr = pr.second;
          bool fr_changed = false;
          if (!jxltran::ApplySetFrameRegionFromDisplay(
                  &parsed, pr.first, input_orient_for_crop, cr.x, cr.y, cr.w,
                  cr.h, &fr_changed)) {
            return false;
          }
          if (fr_changed) wrote_anything = true;
        }
      }
      if (args.crop.set) {
        int32_t crop_x = args.crop.x;
        int32_t crop_y = args.crop.y;
        uint32_t crop_w = args.crop.w;
        uint32_t crop_h = args.crop.h;
        if (input_orient_for_crop != 1) {
          if (!jxltran::ConvertDisplayCropToStorageCanvas(
                  input_orient_for_crop, input_sw_for_crop, input_sh_for_crop,
                  args.crop.x, args.crop.y, args.crop.w, args.crop.h, &crop_x,
                  &crop_y, &crop_w, &crop_h)) {
            return false;
          }
        }
        const bool crop_noop = crop_w == input_sw_for_crop &&
                               crop_h == input_sh_for_crop && crop_x == 0 &&
                               crop_y == 0;
        if (!crop_noop) {
          if (keeps_jbrd && !g_running_undo_check) {
            fprintf(stderr,
                    "jxltran: warning: --crop with JPEG reconstruction data: "
                    "decoders (libjxl) still reconstruct the original, "
                    "uncropped JPEG from this file; add --strip=jbrd to drop "
                    "it\n");
          }
          if (args.file_out) {
            undo_rec.NoteCropApplied(input_sw_for_crop, input_sh_for_crop, crop_x,
                                     crop_y, crop_w, crop_h);
          }
          if (!jxltran::ApplyCrop(&parsed, crop_x, crop_y, crop_w, crop_h)) {
            return false;
          }
          wrote_anything = true;
        }
      }
      const std::vector<size_t>* frame_sel =
          args.frames.set ? &args.frames.indices : nullptr;
      const bool any_loop_filter =
          args.NeedsLoopFilter() || args.GabOptionCount() > 0 ||
          args.NeedsEpfIters() || args.NeedsEpfAmpScale() ||
          args.NeedsEpfUniformity();
      if (args.file_out && any_loop_filter) {
        undo_rec.CaptureLoopFilterBefore(parsed);
      }
      if (args.NeedsLoopFilter()) {
        if (!jxltran::ApplySetLoopFilter(&parsed, args.loop_filter.changes,
                                         frame_sel)) {
          return false;
        }
        wrote_anything = true;
      }
      if (args.GabOptionCount() > 0) {
        if (!jxltran::ApplyGabArgs(&parsed, gab_args, frame_sel)) return false;
        wrote_anything = true;
      }
      if (args.NeedsEpfIters()) {
        if (!jxltran::ApplyEpfIters(&parsed, args.epf_iters.iters, frame_sel)) {
          return false;
        }
        wrote_anything = true;
      }
      if (args.NeedsEpfAmpScale()) {
        if (!jxltran::ApplyEpfAmplitudeScale(&parsed, args.epf_amp_scale.factor,
                                            frame_sel)) {
          return false;
        }
        if (args.epf_amp_scale.factor != 1.f) wrote_anything = true;
      }
      if (args.NeedsEpfUniformity()) {
        bool epf_u_changed = false;
        if (!jxltran::ApplyEpfSharpUniformity(&parsed, args.epf_uniform.value,
                                              frame_sel, &epf_u_changed)) {
          return false;
        }
        if (epf_u_changed) wrote_anything = true;
      }
      if (args.file_out && any_loop_filter) {
        undo_rec.FinalizeLoopFilterUndo(parsed);
      }
      if (args.NeedsLfSmoothing()) {
        std::vector<size_t> lf_changed;
        size_t lf_eligible = 0;
        if (!jxltran::ApplyAdaptiveLfSmoothing(&parsed, args.lf_smoothing.on,
                                               frame_sel, &lf_changed,
                                               &lf_eligible)) {
          return false;
        }
        // libjxl (0.11 and 0.12) then reconstructs different JPEG
        // coefficients without any error. Allowed for decoder testing.
        if (args.lf_smoothing.on && !lf_changed.empty() && keeps_jbrd) {
          fprintf(stderr,
                  "jxltran: warning: --set-lf-smoothing=on with JPEG "
                  "reconstruction data: current decoders (libjxl) reconstruct "
                  "a different JPEG from this file\n");
        }
        if (!lf_changed.empty()) {
          wrote_anything = true;
          if (args.file_out) {
            undo_rec.NoteAdaptiveLfSmoothingChange(args.lf_smoothing.on,
                                                   lf_changed, lf_eligible);
          }
        }
      }
      if (args.NeedsSplinesSet()) {
        jxltran::SplinesApplySummary spline_summary;
        if (!jxltran::ApplySplinesFromFile(&parsed, args.set_splines_from,
                                           frame_sel, &spline_summary)) {
          return false;
        }
        if (args.file_out) {
          for (size_t fi : spline_summary.replaced_frames) {
            undo_rec.NoteSplineBitsReplaced(parsed, orig_bytes, orig_size, fi);
          }
          if (!spline_summary.added_on_spline_free.empty()) {
            undo_rec.NoteSplinesAddedOnFrames(spline_summary.added_on_spline_free);
          }
        }
        wrote_anything = true;
      }
      if (args.NeedsPhotonNoiseAny()) {
        if (args.file_out) {
          undo_rec.CapturePhotonNoiseBeforeApply(parsed, frame_sel);
        }
        bool ok = true;
        if (args.NeedsPhotonNoiseIso()) {
          ok = jxltran::ApplyPhotonNoiseIso(&parsed, true, args.photon_iso.iso,
                                            frame_sel);
        } else {
          ok = jxltran::ApplyPhotonNoiseWeights(&parsed, true, args.photon_weights,
                                                frame_sel);
        }
        if (!ok) return false;
        if (args.file_out) {
          undo_rec.FinalizePhotonNoiseAfterApply(parsed);
        }
        wrote_anything = true;
      }
      if (args.NeedsLfDcQuantMul()) {
        float m[3] = {args.lf_dc_quant_mul.mx, args.lf_dc_quant_mul.my,
                      args.lf_dc_quant_mul.mb};
        std::vector<size_t> lf_dc_splice;
        if (args.file_out) {
          jxltran::ListLfDcQuantMulTargetFrames(parsed, m, frame_sel,
                                                &lf_dc_splice);
        }
        if (args.file_out) {
          undo_rec.NoteLfDcQuantBefore(parsed, lf_dc_splice);
        }
        if (!jxltran::ApplyLfDcQuantMul(&parsed, true, m, frame_sel)) {
          return false;
        }
        wrote_anything = true;
      }
      if (args.NeedsSetLfDcQuant()) {
        std::vector<size_t> lf_dc_frames;
        for (size_t fi = 0; fi < parsed.frames.size(); ++fi) {
          const uint32_t ft = parsed.frames[fi].frame.frame_type;
          if ((ft == jxltran::kFrameTypeRegular ||
               ft == jxltran::kFrameTypeSkipProgressive) &&
              parsed.frames[fi].lf_global_dc_quant_parsed) {
            lf_dc_frames.push_back(fi);
          }
        }
        if (args.file_out) undo_rec.NoteLfDcQuantBefore(parsed, lf_dc_frames);
        if (!jxltran::ApplySetLfDcQuant(&parsed, args.set_lf_dc_quant.changes,
                                        frame_sel)) {
          return false;
        }
        wrote_anything = true;
      }
      const bool quant_region_edit = sat_dequant || args.NeedsSetQmScale() ||
                                     args.NeedsSetLfChanCorr() ||
                                     args.NeedsLfGlobalScale();
      if (args.file_out && quant_region_edit) {
        undo_rec.NoteQuantRegionBefore(parsed);
      }
      if (sat_dequant) {
        if (args.file_out) {
          std::vector<size_t> lf_dc_frames;
          for (size_t fi = 0; fi < parsed.frames.size(); ++fi) {
            if (parsed.frames[fi].lf_global_dc_quant_parsed) {
              lf_dc_frames.push_back(fi);
            }
          }
          undo_rec.NoteLfDcQuantBefore(parsed, lf_dc_frames);
        }
        jxltran::SaturationReport rep;
        if (!jxltran::ApplySaturation(&parsed, args.saturation.value, frame_sel,
                                      &rep)) {
          return false;
        }
        if (!g_running_undo_check) {
          for (const std::string& line : rep.lines) {
            fprintf(stderr, "jxltran: saturation: %s\n", line.c_str());
          }
          const auto list = [](const std::vector<size_t>& v) {
            std::string out;
            for (size_t i = 0; i < v.size(); ++i) {
              out += (i ? "," : "") + std::to_string(v[i]);
            }
            return out;
          };
          if (!rep.modular_skipped.empty()) {
            fprintf(stderr,
                    "jxltran: warning: --saturation: Modular frame(s) %s not "
                    "changed (in Modular, the B dequantization scales B itself, "
                    "not B - Y)\n",
                    list(rep.modular_skipped).c_str());
          }
          if (!rep.lf_frame_users.empty()) {
            fprintf(stderr,
                    "jxltran: warning: --saturation: frame(s) %s take their LF "
                    "from an LF frame (progressive DC, Modular): only the HF "
                    "chroma is scaled\n",
                    list(rep.lf_frame_users).c_str());
          }
          if (!rep.ycbcr_frames.empty()) {
            fprintf(stderr,
                    "jxltran: warning: --saturation: not an XYB image "
                    "(recompressed JPEG / YCbCr): only the LF chroma (Cb, Cr "
                    "8x8 block averages) is scaled, not the detail\n");
          }
        }
        if (!rep.lines.empty()) wrote_anything = true;
      }
      if (args.NeedsSetQmScale()) {
        if (!jxltran::ApplySetQmScale(&parsed, args.set_qm_scale.changes,
                                      frame_sel)) {
          return false;
        }
        wrote_anything = true;
      }
      if (args.NeedsSetLfChanCorr()) {
        if (!jxltran::ApplySetLfChanCorr(&parsed, args.set_lf_chan_corr.changes,
                                         frame_sel)) {
          return false;
        }
        wrote_anything = true;
      }
      if (args.file_out && (args.NeedsLfDcQuantMul() ||
                            args.NeedsSetLfDcQuant() || sat_dequant)) {
        undo_rec.FinalizeLfDcQuantUndo(parsed);
      }
      // libjxl reconstructs the JPEG from jbrd + the coefficients, which these
      // edits do not touch: the JPEG keeps its colours.
      if ((args.NeedsLfDcQuantMul() || sat_dequant) && keeps_jbrd &&
          !g_running_undo_check &&
          std::any_of(parsed.frames.begin(), parsed.frames.end(),
                      [](const jxltran::FramedUnit& fu) {
                        return fu.lf_global_dc_quant_edit;
                      })) {
        fprintf(stderr,
                "jxltran: warning: the LF dequantization change only applies to "
                "the decoded JXL: the JPEG reconstructed from this file (jbrd) "
                "keeps its original colours; add --strip=jbrd to drop "
                "reconstruction\n");
      }
      if (args.NeedsLfGlobalScale()) {
        if (args.file_out) {
          undo_rec.CaptureLfGlobalScaleBeforeApply(parsed, frame_sel,
                                                   args.lf_global_scale.value);
        }
        if (!jxltran::ApplyLfGlobalScale(&parsed, true,
                                         args.lf_global_scale.value,
                                         frame_sel)) {
          return false;
        }
        wrote_anything = true;
      }
      if (args.lf_global_scale_unpad.set &&
          !jxltran::ApplyLfGlobalUnpad(&parsed,
                                       args.lf_global_scale_unpad.pairs)) {
        return false;
      }
      if (args.file_out && quant_region_edit) {
        undo_rec.FinalizeQuantRegionUndo(parsed);
      }
      if (args.group_order != jxltran::TocGroupOrderCli::kKeep) {
        if (args.file_out) {
          undo_rec.CaptureTocBeforeGroupOrder(parsed, frame_sel, orig_bytes,
                                              orig_size);
        }
        bool toc_changed = false;
        if (!jxltran::ApplyTocGroupOrder(&parsed, args.group_order, args.center_x,
                                        args.center_y,
                                        &args.group_order_list.groups,
                                        frame_sel, &toc_changed)) {
          return false;
        }
        if (args.file_out) {
          undo_rec.FinalizeTocGroupOrderAfterApply(toc_changed);
        }
        if (toc_changed) wrote_anything = true;
      }
      if (args.NeedsTocPermutation()) {
        bool toc_changed = false;
        for (const auto& e : args.toc_permutation.entries) {
          if (!jxltran::ApplyTocPermutationRestore(&parsed, e.frame, e.bytes,
                                                   e.nbits, &toc_changed)) {
            return false;
          }
        }
        if (args.file_out) {
          undo_rec.SetCodestreamNotReversible(
              "--toc-permutation (undo helper)");
        }
        wrote_anything = true;
      }
      // Before --keep-listed-frames, so indices address input frames and a
      // retyped frame can legally become the last kept one.
      if (args.NeedsSetFrameTypes()) {
        if (!apply_frame_types(frame_types_late)) return false;
        if (args.file_out && args.NeedsKeepListedFrames()) {
          undo_rec.SetCodestreamNotReversible(
              "--set-frame-types with --keep-listed-frames: undo frame "
              "indices would refer to the pre-reorder codestream");
        }
        wrote_anything = true;
      }
      const std::vector<size_t>& keep_order_sel =
          args.keep_frames.set ? args.keep_frames.indices_ordered
                               : args.frames.indices_ordered;
      const bool keep_and_blends =
          args.NeedsKeepListedFrames() && args.NeedsSetFrameBlends();
      bool did_early_keep_for_blends = false;
      if (keep_and_blends) {
        const size_t n_before_keep = parsed.frames.size();
        bool keep_changed = false;
        jxltran::KeepReorderUndoSpec keep_undo;
        if (!jxltran::ApplyKeepListedFrames(
                &parsed, keep_order_sel, &keep_changed,
                args.file_out ? &keep_undo : nullptr, !g_running_undo_check)) {
          return false;
        }
        if (args.file_out && !keep_undo.forward_order.empty()) {
          undo_rec.NoteKeepReorder(std::move(keep_undo),
                                   parsed.image.metadata.num_extra);
        } else if (args.file_out && args.keep_listed_frames && keep_changed &&
                   keep_undo.forward_order.empty()) {
          undo_rec.SetCodestreamNotReversible(
              "--keep-listed-frames: frames were dropped (undo needs every "
              "codestream frame kept at least once)");
        }
        if (keep_changed) wrote_anything = true;
        std::vector<jxltran::FrameBlendOverride> blend_ov =
            args.set_frame_blends.overrides;
        if (!jxltran::RemapFrameBlendOverridesForKeepOrder(
                keep_order_sel, n_before_keep, &blend_ov)) {
          return false;
        }
        if (args.file_out) {
          undo_rec.NoteFrameBlendBeforeOverrides(parsed, blend_ov);
        }
        if (!jxltran::ApplyFrameBlendOverrides(&parsed, blend_ov)) {
          return false;
        }
        wrote_anything = true;
        did_early_keep_for_blends = true;
      }
      if (args.NeedsSetFrameBlends() && !did_early_keep_for_blends) {
        if (args.file_out) {
          undo_rec.NoteFrameBlendBeforeOverrides(
              parsed, args.set_frame_blends.overrides);
        }
        if (!jxltran::ApplyFrameBlendOverrides(&parsed,
                                              args.set_frame_blends.overrides)) {
          return false;
        }
        wrote_anything = true;
      }
      if (args.NeedsClearSplinesFrames()) {
        if (!jxltran::ApplyClearSplinesOnFrames(
                &parsed, args.clear_splines_frames.indices)) {
          return false;
        }
        if (args.file_out) {
          for (size_t fi : args.clear_splines_frames.indices) {
            undo_rec.NoteSplineBitsReplaced(parsed, orig_bytes, orig_size, fi);
          }
        }
        wrote_anything = true;
      }
      if (args.NeedsSetSplineBits()) {
        for (const auto& e : args.set_spline_bits.entries) {
          if (!jxltran::ApplySetSplineBits(&parsed, e.frame, e.bytes, e.nbits)) {
            return false;
          }
          if (args.file_out) {
            undo_rec.NoteSplineBitsReplaced(parsed, orig_bytes, orig_size,
                                            e.frame);
          }
        }
        wrote_anything = true;
      }
      if (args.NeedsLfGlobalChunk0TailTrim()) {
        for (const auto& pr : args.lf_chunk0_tail_trim.pairs) {
          if (!jxltran::ApplyLfGlobalPhysicalChunk0TailTrim(&parsed, pr.first,
                                                            pr.second)) {
            return false;
          }
        }
        wrote_anything = true;
      }
      if (args.NeedsSetFrameDurations()) {
        if (args.file_out) {
          for (const auto& pr : args.set_frame_durations.pairs) {
            undo_rec.NoteFrameDurationBeforeChange(parsed, pr.first);
          }
        }
        if (!jxltran::ApplyFrameDurationOverrides(
                &parsed, args.set_frame_durations.pairs)) {
          return false;
        }
        wrote_anything = true;
      }
      if (args.NeedsKeepListedFrames() && !did_early_keep_for_blends) {
        bool keep_changed = false;
        jxltran::KeepReorderUndoSpec keep_undo;
        if (!jxltran::ApplyKeepListedFrames(
                &parsed, keep_order_sel, &keep_changed,
                args.file_out ? &keep_undo : nullptr, !g_running_undo_check)) {
          return false;
        }
        if (args.file_out && !keep_undo.forward_order.empty()) {
          undo_rec.NoteKeepReorder(std::move(keep_undo),
                                   parsed.image.metadata.num_extra);
        } else if (args.file_out && args.keep_listed_frames && keep_changed &&
                   keep_undo.forward_order.empty()) {
          undo_rec.SetCodestreamNotReversible(
              "--keep-listed-frames: frames were dropped (undo needs every "
              "codestream frame kept at least once)");
        }
        if (keep_changed) wrote_anything = true;
      }
      if (args.NeedsSetFrameNames()) {
        if (args.file_out) {
          for (const auto& pr : args.set_frame_names.pairs) {
            undo_rec.NoteFrameNameBeforeChange(parsed, pr.first);
          }
        }
        if (!jxltran::ApplySetFrameNames(&parsed, args.set_frame_names.pairs)) {
          return false;
        }
        wrote_anything = true;
      }
      if (args.NeedsSetFrameTypes() &&
          !jxltran::ValidateFrameTypesDecodable(parsed)) {
        return false;
      }
      if (!wrote_anything) {
        return true;
      }
      if (args.file_out) {
        undo_rec.NoteHiddenBlendSources(frame_headers_before, canvas_w_before,
                                        canvas_h_before, parsed);
      }
      // Edits expand packed image metadata. When this run changed it and it is
      // back at the defaults (e.g. an undo), pack it as libjxl would, so the
      // original bytes come back. Untouched metadata is left as it was.
      if (!parsed.image.metadata.all_default &&
          !jxltran::ImageMetadataBitsEqual(metadata_before,
                                           parsed.image.metadata) &&
          jxltran::ImageMetadataEqualsAllDefault(parsed.image.metadata)) {
        parsed.image.metadata.all_default = true;
      }
      orientation_out = parsed.image.metadata.orientation;
      if (orientation_out < 1 || orientation_out > 8) orientation_out = 1;
      std::vector<uint8_t> out;
      if (!jxltran::WriteCodestream(parsed, orig_bytes, &out)) return false;
      if (args.file_out) {
        undo_rec.FinalizeSplineLfGlobalChunk0TailTrim(orig_bytes, orig_size,
                                                      out.data(), out.size());
      }
      *cs = std::move(out);
      return true;
    };

    if (is_container) {
      std::vector<uint8_t> cs;
      if (!jxltran::ReassembleCodestream(boxes, &cs)) return 1;
      const std::vector<uint8_t> cs_before = cs;
      if (!transform_codestream(&cs)) return 1;
      ReplaceCodestreamInBoxes(&boxes, cs_before, std::move(cs));
      // A recompressed JPEG carries its orientation in Exif too: keep the
      // JPEG that decoders reconstruct consistent with the codestream.
      if (keeps_jbrd && orientation_out != orientation_in) {
        bool brob_exact = true;
        const jxltran::JpegExifSync sync =
            jxltran::SyncJpegReconstructionOrientation(&boxes, orientation_out,
                                                       &brob_exact);
        const bool quiet = g_running_undo_check;
        if (sync == jxltran::JpegExifSync::kUpdated && !brob_exact && !quiet) {
          fprintf(stderr,
                  "jxltran: note: Exif orientation updated; its brob box was "
                  "recompressed with different settings than the input's, so "
                  "its bytes differ (content is exact)\n");
        } else if (sync == jxltran::JpegExifSync::kNoExif && !quiet) {
          fprintf(stderr,
                  "jxltran: warning: the new orientation only applies to the "
                  "JXL image, not to the JPEG reconstructed from it: that JPEG "
                  "has no Exif to update, so it keeps orientation 1 (adding "
                  "Exif to jbrd is not supported); add --strip=jbrd to drop "
                  "JPEG reconstruction\n");
        } else if (sync == jxltran::JpegExifSync::kNeedsBrotli && !quiet) {
          fprintf(stderr,
                  "jxltran: warning: the new orientation only applies to the "
                  "JXL image, not to the JPEG reconstructed from it: its Exif "
                  "is Brotli-compressed (brob) and this jxltran has no "
                  "brotli, so it keeps orientation %u\n",
                  orientation_in);
        } else if (sync == jxltran::JpegExifSync::kFailed && !quiet) {
          fprintf(stderr,
                  "jxltran: warning: the new orientation only applies to the "
                  "JXL image, not to the JPEG reconstructed from it: its Exif "
                  "could not be updated, so it keeps orientation %u\n",
                  orientation_in);
        }
      }
    } else {
      if (!transform_codestream(&codestream)) return 1;
    }
    if (args.file_out) {
      undo_rec.FinalizePipelineCompatibility();
    }
  }

  // ── Determine whether output uses a container ────────────────────────────
  bool output_container;
  switch (args.container) {
    case ContainerOpt::kAsIs:
      output_container = is_container;
      break;
    case ContainerOpt::kNo:
      output_container = false;
      break;
    case ContainerOpt::kYes:
      output_container = true;
      break;
    case ContainerOpt::kIfNeeded:
      output_container = is_container && jxltran::HasMetadataBoxes(boxes);
      break;
  }

  if (meta_set && !output_container) {
    fprintf(stderr,
            "jxltran: --set-exif/--set-xmp/--set-jumbf require container output "
            "(--container cannot be no).\n");
    return 1;
  }

  // ── Produce output ────────────────────────────────────────────────────────
  std::vector<uint8_t> output;
  if (!output_container) {
    // Output a bare codestream.
    if (is_container) {
      if (!jxltran::ReassembleCodestream(boxes, &output)) return 1;
    } else {
      output = std::move(codestream);
    }
  } else {
    // Output a container.
    if (is_container) {
      // Serialize the (possibly transformed) box list.
      for (const auto& box : boxes) {
        jxltran::SerializeBox(box, &output);
      }
      if (input_last_box_to_eof && !boxes.empty() &&
          memcmp(boxes.back().type, input_last_box_type, 4) == 0 &&
          8 + boxes.back().data.size() <= 0xFFFFFFFFu) {
        const size_t off = output.size() - 8 - boxes.back().data.size();
        output[off] = output[off + 1] = output[off + 2] = output[off + 3] = 0;
      }
    } else {
      // Wrap bare codestream in a minimal container.
      jxltran::WriteJxlSignatureBox(&output);
      jxltran::WriteJxlFtypBox(&output);
      jxltran::JxlBox jxlc;
      memcpy(jxlc.type, "jxlc", 4);
      jxlc.data = std::move(codestream);
      jxltran::SerializeBox(jxlc, &output);
    }
  }

  if (!WriteFile(args.file_out, output)) return 1;

  if (args.file_out && !g_running_undo_check) {
    std::string undo_line;
    const bool have_undo = undo_rec.BuildUndoCommandLine(
        argv[0], args.file_out, "restored.jxl", &undo_line);
    std::string pretty_undo;
    if (have_undo && FormatUndoCommand(undo_line, &pretty_undo)) {
      printf("reversible_undo: %s\n", pretty_undo.c_str());
    }
    // Nothing changed in the codestream: undoing is a plain pass.
    const bool identity = !have_undo && undo_rec.box_pipeline_reversible() &&
                          undo_rec.codestream_undo_supported() &&
                          !undo_rec.has_any_step();
    if (args.check_reversible) {
      if (!have_undo && !identity) {
        const char* why = undo_rec.block_reason() != nullptr
                              ? undo_rec.block_reason()
                              : undo_rec.undo_fail_reason();
        if (why != nullptr) {
          fprintf(stderr, "jxltran: not reversible: %s\n", why);
        }
        printf("reversible_check: not_reversible\n");
      } else {
        // Run exactly the command just printed, as the user would, and compare
        // what it restores with the input.
        const std::string restored_path =
            std::string(args.file_out) + ".undo-check.jxl";
        std::vector<std::string> words;
        bool split_ok = true;
        if (have_undo) {
          // Parse the command as printed (quoting, word order, line
          // continuations), with only the restored file name replaced.
          std::string check_line, pretty_check;
          undo_rec.BuildUndoCommandLine(argv[0], args.file_out,
                                        restored_path.c_str(), &check_line);
          split_ok = FormatUndoCommand(check_line, &pretty_check) &&
                     SplitShellCommand(pretty_check, &words);
        } else {
          words = {argv[0], args.file_out, restored_path};
        }
        bool same = false;
        if (split_ok) {
          std::vector<const char*> nested_argv;
          for (const std::string& w : words) nested_argv.push_back(w.c_str());
          nested_argv.push_back(nullptr);
          g_running_undo_check = true;
          const int rc = RunJxltran(static_cast<int>(words.size()),
                                    nested_argv.data());
          g_running_undo_check = false;
          std::vector<uint8_t> restored;
          if (rc == 0 && ReadFile(restored_path.c_str(), &restored)) {
            std::vector<uint8_t> restored_cs;
            std::vector<jxltran::JxlBox> rboxes;
            if (jxltran::IsJxlContainer(restored.data(), restored.size())) {
              same = jxltran::ParseBoxes(restored.data(), restored.size(),
                                         &rboxes) &&
                     jxltran::ReassembleCodestream(rboxes, &restored_cs) &&
                     restored_cs == codestream_before_transform;
            } else {
              same = restored == codestream_before_transform;
            }
            // Metadata (Exif, jbrd, ...) must come back as well.
            same = same && MetadataBoxContents(rboxes) ==
                               MetadataBoxContents(input_boxes);
            if (same && restored != input) {
              printf("reversible_note: content restored, but the file is not "
                     "byte-identical to the input\n");
            }
          }
        }
        remove(restored_path.c_str());
        printf("reversible_check: %s\n", same ? "ok" : "mismatch");
      }
    }
  }
  return 0;
}
