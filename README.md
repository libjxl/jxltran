# jxltran

**jxltran** is a small command-line tool in the spirit of **jpegtran**, but for **JPEG XL** (ISO/IEC 18181). It rewrites JXL files **without** a full decode-and-encode round trip: it operates on the container and codestream layout so pixel data and compression remain bit-identical where the tool does not intentionally change them.

Typical uses:

- Remux the **ISOBMFF container** (strip or add a container, adjust `jxlp` box layout).
- **Reorder or merge** `jxlp` partial-codestream boxes (including out-of-order delivery cases).
- Edit **orientation** and **crop** metadata in the image header when that can be done as a lossless metadata change.
- Adjust **restoration filter (Gaborish)** parameters where the bitstream path supports it.

It is **not** a general-purpose encoder or decoder; for creating or decoding pixels to/from JXL, use tools such as **cjxl** and **djxl** from the JPEG XL reference implementation.

## Requirements

- **C++17** compiler  
- **CMake** 3.16 or newer  
- Optional: **Brotli** (encode + decode libraries and headers) for `brob`-wrapped boxes. Without Brotli, the tool still builds; brob handling is disabled at compile time.

## Build (standalone)

From this directory:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The `jxltran` binary is written to `build/` (Release or your chosen configuration).

To disable the optional Brotli probe:

```bash
cmake -S . -B build -DJXLTRAN_ENABLE_BROTLI=OFF
```

### Web demo

With `emcc` (Emscripten) on `PATH`, the build also regenerates `web-demo/jxltran.js` (or run `web-demo/build.sh` directly). Brotli is compiled into the wasm from source when one is given, e.g. libjxl's copy:

```bash
cmake -S . -B build -DJXLTRAN_BROTLI_SRC=/path/to/libjxl/third_party/brotli
# or: BROTLI_SRC=/path/to/brotli web-demo/build.sh
```

Without it the wasm has no `brob` support (e.g. orientation changes on recompressed JPEGs cannot update Brotli-compressed Exif).

## Usage

Synopsis:

```text
jxltran INPUT [OUTPUT] [OPTION]...
jxltran INPUT --info
```

With **`--info`**, omit **`OUTPUT`**: the tool prints to stdout: `dimensions: W x H` (orientation-correct, like `djxl`), `animation: yes|no`, and one **`frame_region: N WxH+X+Y`** line per frame (same display space and `WxH+X+Y` convention as **`--crop`**), then exits.

Use **`jxltran -h`** or **`jxltran --help`** for the full generated help (including verbose per-option text). The sections below group options by theme.

### Positional arguments

| Argument | Role |
|----------|------|
| `INPUT` | Source JPEG XL file (container or bare codestream). |
| `OUTPUT` | Destination file (omit with **`--info`**, **`--extract-*`**, and other read-only modes). |

### Inspection (no `OUTPUT`)

| Option | What it does |
|--------|----------------|
| `--info` | Print dimensions, animation flag, and one `frame_region` line per frame (oriented display space); exit. No other transform/remux flags except optional **`-v`**. |

### Container and metadata (ISOBMFF)

These flags concern the **file wrapper**: whether output is bare codestream or a BMFF container, how `jxlc` / `jxlp` and other boxes are ordered or merged, stripping metadata, Brotli `brob` handling, and replacing or extracting sidecar payloads (ICC lives in the codestream; Exif/XMP/JUMBF are boxes).

| Option | Argument | What it does |
|--------|----------|----------------|
| `--container` | `keep` \| `no` \| `yes` \| `if-needed` | Container vs bare codestream (default `keep`). `no` drops the wrapper and **all** metadata boxes; multiple `jxlp` parts are concatenated in counter order (same payload as after **`--jxlp merge`**; **`--jxlp`** is ignored for bare output). |
| `--jxlp` | `keep` \| `sort` \| `merge` | When output is a container: leave `jxlp` layout as-is, sort by counter, or merge into one `jxlc` (default `keep`). |
| `--strip` | `exif` \| `xmp` \| `jumbf` \| `jbrd` \| `all` \| comma list | Remove listed metadata boxes from the container. |
| `--box-order` | `keep` \| `before-codestream` \| `after-codestream` \| `TYPE[,…]` | Control ordering of boxes in the output container. |
| `--brob` | `keep` \| `compress[:TYPE[,…]]` \| `decompress` | `brob`-wrapped metadata: leave, compress eligible types, or decompress. Requires a Brotli-enabled build; otherwise only `keep` is effective. |
| `--set-exif` | `FILE` | Replace or add the Exif box from `FILE`; removes existing Exif / brob-wrapped Exif. Bare input is wrapped in a minimal container. |
| `--set-xmp` | `FILE` | Same idea for the XMP (`xml `) box. |
| `--set-jumbf` | `FILE` | Same idea for the JUMBF (`jumb`) box. |
| `--extract-icc` | `FILE` | Write embedded ICC from the codestream to `FILE` and exit. |
| `--extract-exif` | `FILE` | Write first Exif box payload (raw TIFF Exif block) to `FILE` and exit; brob-wrapped Exif is expanded when Brotli is available. |
| `--extract-xmp` | `FILE` | Write first XMP box payload to `FILE` and exit. |
| `--extract-jumbf` | `FILE` | Write first JUMBF payload to `FILE` and exit. |
| `--extract-splines` | `FILE` | Write LF-global spline data as text to `FILE` and exit (format matches **`--set-splines-from`**; optional **`--frames`**). |

### Image header, animation timing, and canvas

Fields in the **image header** (and related metadata-only canvas changes): orientation, animation loop / ticks-per-second, XYB opsin adjustments, bits-per-sample hint, and **`--crop`** (display-space canvas size and origin).

| Option | Argument | What it does |
|--------|----------|----------------|
| `--set-orientation` | `1`–`8`, `90`, `180`, `270` | Set Exif-style orientation (absolute). `90` / `180` / `270` are clockwise degrees (same as tags `6` / `3` / `8`). On a recompressed JPEG (with a `jbrd` box), the Exif orientation tag is set to the same value, so the JPEG that decoders reconstruct is rotated as well: only the tag's value changes, or, if the Exif had no orientation tag, a copy of IFD0 with the tag is appended (the `jbrd` marker length is updated; the undo removes it again). Brotli-compressed (`brob`) Exif needs a build with brotli; it is recompressed with the settings that reproduce the input box. Without an Exif marker in `jbrd`, jxltran warns that the reconstructed JPEG keeps orientation 1. `--info` prints the Exif box's tag as `exif_box_orientation:`. |
| `--set-orientation-relative` | `1`–`8`, `90`, `180`, `270` | Compose this transform *after* the file’s current orientation (Exif kept in sync as above). Mutually exclusive with **`--set-orientation`**. |
| `--set-bits-per-sample` | `1`–`32` | Set image-header `bits_per_sample`. For XYB-encoded images this is mainly a decoder output-precision hint; for non-XYB images it is part of the coded representation. |
| `--set-main-float` | `0` or `1` | Set image-header `float_sample` for the main channel (`0` = integer, `1` = float). |
| `--set-main-exp` | `2`–`8` | Exponent bits for float main samples (meaningful with `--set-main-float=1` or when the file is already float). |
| `--set-extra-channel` | `INDEX:key=val,...` | Edit **ExtraChannelInfo** for extra channel `INDEX` (`0`…`num_extra−1`). **`dim_shift`** and the number of extra channels are fixed. Keys: `d_alpha` (`0`/`1`), `type` (slug: `alpha`, `spot`, `depth`, `black`, `cfa`, `thermal`, `optional`, `unknown`), `bits`, `float`, `exp`, `assoc` / `alpha_associated`, `name_hex`, `cfa`, `spot_r` / `spot_g` / `spot_b` / `spot_solidity` / `spot_a`. Repeat the option for multiple channels. **`--info`** prints one `extra_channel:` line per channel. |
| `--set-num-loops` | `N` | Animation loop count (`0` = infinite); animated images only. |
| `--set-tps` | `N`, `N/D`, or `P%` | Ticks per second (`P%` scales the file’s current TPS); animated images only. |
| `--opsin-exposure` | `EV` | XYB only: exposure in stops (linear RGB after XYB→RGB). |
| `--opsin-temperature` | `T` | XYB only: warmth (−100..+100). |
| `--opsin-tint` | `T` | XYB only: green vs magenta (−100..+100). |
| `--opsin-hue` | `T` | XYB only: hue rotation of linear RGB about the grey axis, keeping Rec. 709 luminance (greys stay grey; HSL-like); −100..100 → −120°..+120°. |
| `--set-opsin` | `SPEC` | XYB only: set the inverse opsin bundle exactly: `default`, `implicit` (custom transform data, default opsin values) or 64 hex digits (16 F16 values: matrix, opsin biases, quant biases). Undo commands of the **`--opsin-*`** options use this. |
| `--crop` | `WxH` or `WxH+X+Y` | Metadata-only canvas resize/crop; **coordinates are display space** (after orientation, like `djxl`). Extending past the current canvas adds implicit padding. Refused for files with LF frames (progressive DC), whose size cannot be cropped. On a recompressed JPEG, jxltran warns that decoders still reconstruct the uncropped original JPEG (`--strip=jbrd` drops it). |

### Codestream layout: frames and TOC order

Choose **which codestream frames** are kept and in **which order**, optionally **append** another JXL’s frames, and adjust **TOC section order** (permutation of entropy-coded groups in regular / skip-progressive frames). **`--frames`** scopes many later edits to a subset of frames.

| Option | Argument | What it does |
|--------|----------|----------------|
| `--frames` | `N[,N…]` | Limit subsequent frame-level edits to listed codestream indices (`0`-based; see **`--info`**). With **`--keep-listed-frames`** and no **`--keep-frames`**, legacy: same list selects frames to keep. |
| `--keep-frames` | `N[,N…]` | With **`--keep-listed-frames`**: explicit keep list and output order. An index may repeat to copy the frame (e.g. `0,1,2,1` for ping-pong). |
| `--keep-listed-frames` | — | Rewrite codestream to only the frames in **`--keep-frames`** (or **`--frames`** if **`--keep-frames`** omitted); verbatim compressed data; needs `OUTPUT`. Warns when a kept frame now blends over, updates or takes patches from a different frame than before (e.g. reversing an animation whose frames only store what changed); restacking alpha-blended layers is not warned about. |
| `--append-jxl` | `FILE` | After `INPUT`, append frames from another codestream; needs `OUTPUT` and header compatibility. |
| `--append-jxl-skip-compat-check` | — | With **`--append-jxl`**: skip compatibility check (unsafe). |
| `--append-dummy-tail` | — | Append a fixed minimal terminal frame after `INPUT` (alternative to **`--append-jxl`**); needs `OUTPUT`. |
| `--group_order` | `keep` \| `0` \| `1` \| `progressive` \| `custom` | TOC: leave as-is; strip permutation (`0`); **center-first AC order (`1`, matches cjxl)**; strip only when stream order is non-progressive; or a custom AC order from `--group_order_list`. |
| `--group_order_list` | `G[,G...]` | Custom AC load order: raster group indices loaded first, in this order, in every pass; unlisted groups follow center-first. LF data stays in front. Implies `--group_order=custom`. |
| `--center_x`, `--center_y` | `X`, `Y` | With `--group_order=1` or `custom`: spiral center in pixels (`-1` = image center). Ignored otherwise. |

### Per-frame signal: blending, timing, layout, restoration

Edits to **per-frame** codestream fields: blend parameters, animation tick duration, frame name bytes, display **`frame_region`**, **Gaborish** restoration weights, **EPF** loop-filter strength, **photon noise** LUT, and **LF-global splines** (replace from a text file produced by **`--extract-splines`**).

| Option | Argument | What it does |
|--------|----------|----------------|
| `--set-frame-blends` | `SPEC[,SPEC…]` | Per-frame blend overrides (`INDEX:MODE` and optional fields). |
| `--set-frame-durations` | `INDEX:TICKS[,…]` | Set animation tick duration per frame. |
| `--set-frame-names` | `INDEX:VALUE[,…]` | Set or clear per-frame name bytes: `VALUE` is even-length hex (as in **`--info`** `name_hex=`), an unquoted literal when it is not even-length all-hex (no spaces), or a double-quoted literal for spaces and similar (`\\`, `\"` inside quotes); `INDEX:` alone clears. |
| `--set-frame-region` | `INDEX:WxH+X+Y[,…]` | Move a frame’s display rectangle (same oriented space as **`--info`** / **`--crop`**); size unchanged. |
| `--gab-blur` | `A` | Reversible Gaborish blur (`A` ≥ 0); mutually exclusive with other **`--gab-*`**. |
| `--gab-sharpen` | `A` | Reversible Gaborish sharpen; mutually exclusive with other **`--gab-*`**. |
| `--gab-weights` | `x1,x2,y1,y2,b1,b2` | Six explicit Gaborish weights; mutually exclusive with other **`--gab-*`**. |
| `--set-epf-iters` | `N` | Edge-preserving filter iteration count (`0`–`3`). |
| `--set-lf-smoothing` | `on` \| `off` | Adaptive LF smoothing flag (`kSkipAdaptiveDCSmoothing`) in VarDCT frames. `on` is allowed but warns for chroma-subsampled frames (libjxl rejects them) and for files keeping `jbrd` (libjxl reconstructs a different JPEG); these outputs are useful for testing decoders. Reported per frame by `--info` as `lf_smoothing:`. |
| `--set-epf-amplitude-scale` | `F` | Scale overall EPF strength. |
| `--set-epf-uniformity` | `U` | VarDCT: mix default EPF sharpness ramp toward uniform (`0`..`1`). |
| `--set-loop-filter` | `SPEC` \| `FRAME:SPEC[,…]` | Replace the whole loop filter bundle (Gaborish + EPF): `default` is the 1-bit all-default form, anything else is the hex of a serialized bundle. This is how undo commands restore **`--gab-*`** / **`--set-epf-*`** edits exactly. |
| `--lf-dc-quant-mul` | `X,Y,B` | Multiply the three LF (DC) dequantization factors in LF-global. |
| `--set-lf-dc-quant` | `SPEC` \| `FRAME:SPEC[,…]` | Set the LF dequantization bundle exactly: `default` (1-bit implicit form) or 12 hex digits (three F16 values). Undo commands of **`--lf-dc-quant-mul`** use this. |
| `--lf-global-scale` | `N` | VarDCT: set the quantizer `global_scale` (`1`..`73728`; libjxl encodes at most 32768, recompressed JPEGs use 65536). |
| `--lf-global-unpad` | `FRAME:BITS[,…]` | With **`--lf-global-scale`** or **`--set-lf-chan-corr`**: remove the zero bits an earlier edit appended to LF-global instead of padding again (emitted by undo commands; old name `--lf-global-scale-unpad`). |
| `--saturation` | `S` | Scale the colour saturation by `S` (header fields only, exact undo). **XYB images** (VarDCT and Modular, all frames): left-multiplies the inverse opsin matrix by `Sat(S) = S·I + (1−S)·1·wᵀ` (w = Rec. 709 luma weights), i.e. `RGB' = Yl + S·(RGB − Yl)` in linear light, exact per pixel; `0 ≤ S ≤ 8`, `0` = greyscale; combines with the **`--opsin-*`** sliders and **`--opsin-inverse`**. **Otherwise** (or with `--saturation-method=dequant`), VarDCT only: LF: `m_x_lf`, `m_b_lf` ×S. XYB HF: `x_qm_scale` / `b_qm_scale` in steps of ×0.8 (rounded towards less change, clamped to 0..7), with the chroma-from-luma factors scaled along. Prints the method and effective factors. With the dequant method, Modular frames are skipped; recompressed JPEGs only get the LF part (the reconstructed JPEG keeps its colours); frames with an LF frame only get the HF part. Lossless RGB (non-XYB Modular) is refused. |
| `--saturation-method` | `opsin` \| `dequant` | How **`--saturation`** is applied. Default: `opsin` for XYB images, `dequant` otherwise and with **`--frames`** (the opsin matrix applies to all frames). |
| `--set-qm-scale` | `X/B` \| `FRAME:X/B[,…]` | XYB VarDCT: set `x_qm_scale` / `b_qm_scale` (0..7, default `3/2`). Undo commands of **`--saturation`** use this. |
| `--set-lf-chan-corr` | `SPEC` \| `FRAME:SPEC[,…]` | VarDCT: set the LfChannelCorrelation bundle exactly: `default` or `CF/BX/BB/XLF/BLF[/sN]` (colour_factor, F16 base correlations as 4 hex digits, x/b_factor_lf, optional U32 selector). Undo commands of **`--saturation`** use this. |
| `--set-photon-noise-iso` | `ISO` | Rewrite synthetic photon-noise LUT from an ISO-like model (`0` clears). |
| `--set-splines-from` | `FILE` | Replace or insert LF-global splines from text (`FILE`); see restrictions in **`--help`**. |
| `--clear-splines-frames` | `LIST` | Remove the splines of the listed frames. |
| `--set-spline-bits` | `F:NBITS:HEX,…` | Replace a frame's spline entropy bits verbatim (`NBITS` 0 removes them); emitted by the reversible undo of spline edits. |
| `--toc-permutation` | `F:NBITS:HEX,…` | Restore a frame's TOC section order from its stored permutation bits (`NBITS` 0 removes the permutation); emitted by the reversible undo of **`--group_order`**. |

### Undo

Every run that writes a file prints `reversible_undo:` with a jxltran command that turns the output back into the input, when the edits are supported. It can be pasted into a shell as is: `jxltran OUTPUT restored.jxl options…`, on one line when it fits, otherwise one option per line with `\` continuations, quoting only words that need it:

```
$ jxltran alps.jxl alps-crop.jxl --crop=1000x600+200+100 --check_reversible
reversible_undo: jxltran alps-crop.jxl restored.jxl --crop=1442x1080-200-100
reversible_check: ok
```

With **`--check_reversible`**, jxltran runs exactly that command and prints `reversible_check: ok` only if it gives back the original codestream byte for byte, and the same metadata boxes (Exif, `jbrd`, …; compared after Brotli decompression; `reversible_note:` flags a file that is not byte-identical anyway); `not_reversible` means no undo command exists for this combination, and `mismatch` is a bug. With the default `--container=keep` / `--jxlp=keep` the box layout is kept too, so the undo also gives back the original file. A frame reorder is undoable when every frame is kept at least once (repeated frames are dropped again).

### Verbosity

| Option | What it does |
|--------|----------------|
| `-v`, `--verbose` | Trace codestream header parse/rewrite to stderr (byte + bit positions). More `-v` flags mainly affect **`--help`** verbosity. |


## License

Same as the JPEG XL reference implementation (BSD-style; see the repository `LICENSE` file).
